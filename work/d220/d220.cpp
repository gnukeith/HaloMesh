// d220: production call-table generator for the Y20 repaired dspine2 merge.
// Reads pinned source only; extracts constants and predicates; fails on mismatch.
// Scope: host call table, gather bytes, transitions, and illegal synthetic shapes.
// No HIP build, no hardware, no model weights, no timing claim.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Src {
    std::string path;
    std::vector<std::string> lines;
};

std::string slurp(const std::string &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

Src load_src(const std::string &path) {
    Src s;
    s.path = path;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        s.lines.push_back(line);
    }
    return s;
}

int find_line(const Src &s, const std::string &needle) {
    for (size_t i = 0; i < s.lines.size(); ++i)
        if (s.lines[i].find(needle) != std::string::npos) return int(i + 1);
    throw std::runtime_error("missing source line in " + s.path + ": " + needle);
}

const std::string &at(const Src &s, int line) {
    if (line < 1 || line > int(s.lines.size())) throw std::runtime_error("line out of range");
    return s.lines[size_t(line - 1)];
}

uint64_t parse_digits(const std::string &text) {
    uint64_t v = 0;
    bool any = false;
    for (char c : text) {
        if (c == '_') continue;
        if (std::isdigit(static_cast<unsigned char>(c))) {
            v = v * 10 + uint64_t(c - '0');
            any = true;
        } else if (any) {
            break;
        }
    }
    if (!any) throw std::runtime_error("no digits in: " + text);
    return v;
}

uint64_t parse_after(const std::string &line, const std::string &marker) {
    size_t p = line.find(marker);
    if (p == std::string::npos) throw std::runtime_error("marker not found: " + marker);
    return parse_digits(line.substr(p + marker.size()));
}

std::string trim(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

double parse_double_after(const std::string &line, const std::string &marker) {
    size_t p = line.find(marker);
    if (p == std::string::npos) throw std::runtime_error("marker not found: " + marker);
    std::string rest = line.substr(p + marker.size());
    size_t i = 0;
    while (i < rest.size() && std::isspace(static_cast<unsigned char>(rest[i]))) ++i;
    size_t j = i;
    while (j < rest.size() &&
           (std::isdigit(static_cast<unsigned char>(rest[j])) || rest[j] == '.' || rest[j] == '-' ||
            rest[j] == '+')) ++j;
    if (j == i) throw std::runtime_error("no float in: " + line);
    return std::stod(rest.substr(i, j - i));
}

struct Facts {
    // constants
    uint64_t kDspine2Block = 0, kDspine2Rows = 0, kDspine2TopM = 0;
    uint64_t kDspine2Pass1TopK = 0, kDspine2Slots = 0, kDspine2MaxP1 = 0;
    uint64_t kDspine2HybridMaxRows = 0;
    uint64_t kMaxDraftBlock = 0, kSpecBatchRows = 0, kSpecMaxDrafts = 0, kSpecMaxRows = 0;
    uint64_t kSpecSlots = 0, kVocab = 0, kMtpBlock = 0, kDflyRows = 0;
    uint64_t kDraftBackoffRejects = 0, kDraftProbeSteps = 0;
    double kDraftBackoffEma = 0;
    // planner / merge predicate literals
    uint64_t kout_fast_floor = 0;       // fast requires k_out > this
    uint64_t fast_rank_mult = 0;        // n_valid = fast_rank_mult * k_per_rank
    uint64_t probe_k = 0, suffix_multi_cap = 0;
    double ema_low_thresh = 0, ema_mid_thresh = 0;
    uint64_t ema_low_k = 0, ema_mid_k = 0, ema_min_k = 0;
    double ema_mult = 0;
    uint64_t ngram_long = 0, ngram_short = 0;
    uint64_t rdma_world = 0, rdma_links = 0, rdma_max_payload = 0;
    // defaults from engine field declarations
    uint64_t suffix_limit = 0, suffix_min = 0, dspine2_k = 0;
    double dspine2_min_cum_prob = 0;
    bool dspine2_batch_save = false;
    uint64_t spec_max_active = 0, spec_multi_k = 0;
    bool hip_graphs = false, cp_graph = false, rdma_zero_copy = false, adaptive = false;
    // H control-plane defaults/ranges
    double h_temp_default = 0, h_tempmax = 0, h_topp_default = 0, h_topp_min = 0, h_topp_max = 0;
    uint64_t h_topk_default = 0, h_topk_max = 0;
    uint64_t h_suffix_default = 0, h_suffix_max = 0, h_max_batch = 0;
    bool h_spec_default = false, h_mixed_default = false;
    // env ranges
    std::map<std::string, std::pair<uint64_t, uint64_t>> env_ranges;
    // cited line numbers
    std::map<std::string, int> cites;
};

struct EnvParse {
    static std::pair<std::string, std::pair<uint64_t, uint64_t>> parse_number_line(
        const Src &engine, const std::string &env, const std::map<std::string, uint64_t> &vals) {
        for (size_t i = 0; i < engine.lines.size(); ++i) {
            const std::string &l = engine.lines[i];
            if (l.find("\"" + env + "\"") == std::string::npos) continue;
            if (l.find("number(") == std::string::npos) continue;
            // number("ENV", field, lo, hi)
            size_t p = l.find(env);
            p = l.find("\",", p);
            if (p == std::string::npos) continue;
            std::string rest = l.substr(p + 2);
            std::vector<std::string> parts;
            std::string cur;
            int depth = 0;
            for (char c : rest) {
                if (c == '(') ++depth;
                if (c == ')') {
                    if (depth == 0) break;
                    --depth;
                }
                if (c == ',' && depth == 0) {
                    parts.push_back(trim(cur));
                    cur.clear();
                } else {
                    cur.push_back(c);
                }
            }
            parts.push_back(trim(cur));
            if (parts.size() < 3) continue;
            auto resolve = [&](const std::string &tok) -> uint64_t {
                if (!tok.empty() && std::isdigit(static_cast<unsigned char>(tok[0])))
                    return parse_digits(tok);
                auto it = vals.find(tok);
                if (it == vals.end()) throw std::runtime_error("unknown constant in env range: " + tok);
                return it->second;
            };
            uint64_t lo = resolve(parts[1]);
            uint64_t hi = resolve(parts[2]);
            return {env, {lo, hi}};
        }
        throw std::runtime_error("env number() line not found: " + env);
    }
};

Facts extract_facts(const std::string &y20, const std::string &v, const std::string &h) {
    Facts f;
    const std::string rt = y20 + "/runtime/src/";
    Src dsp = load_src(rt + "dspine2.cpp");
    Src ri = load_src(rt + "runtime_internal.hpp");
    Src spec = load_src(rt + "spec.cpp");
    Src eng = load_src(rt + "engine.cpp");
    Src fwd = load_src(rt + "forward.cpp");
    Src loader = load_src(rt + "loader.cpp");
    Src coll = load_src(rt + "collectives.cpp");
    Src mrg = load_src(rt + "multirun_ffn_graph.hpp");
    Src hdr = load_src(y20 + "/include/halomesh_engine.h");
    Src rops = load_src(rt + "runtime_ops.hip");
    Src rdhdr = load_src(v + "/transport/include/halomesh_transport.h");
    Src rdfab = load_src(v + "/transport/src/rdma_fabric.cpp");
    Src hmain = load_src(h + "/src/main.rs");
    Src hffi = load_src(h + "/src/ffi.rs");
    Src hwire = load_src(h + "/src/wire.rs");
    Src hspec = load_src(h + "/src/speculation.rs");
    Src hsched = load_src(h + "/src/scheduler.rs");

    auto c = [&](const std::string &key, const Src &s, const std::string &needle) {
        f.cites[key] = find_line(s, needle);
    };

    c("rt_kDspine2Block", ri, "constexpr int kDspine2Block = 8;");
    f.kDspine2Block = parse_after(at(ri, f.cites["rt_kDspine2Block"]), "= ");
    c("rt_kDspine2Rows", ri, "constexpr unsigned kDspine2Rows = 8;");
    f.kDspine2Rows = parse_after(at(ri, f.cites["rt_kDspine2Rows"]), "= ");
    c("rt_kDspine2TopM", ri, "constexpr uint32_t kDspine2TopM = 16;");
    f.kDspine2TopM = parse_after(at(ri, f.cites["rt_kDspine2TopM"]), "= ");
    c("rt_kDspine2Pass1TopK", ri, "constexpr uint32_t kDspine2Pass1TopK = 1024;");
    f.kDspine2Pass1TopK = parse_after(at(ri, f.cites["rt_kDspine2Pass1TopK"]), "= ");
    c("rt_kDspine2Slots", ri, "constexpr uint32_t kDspine2Slots = 16;");
    f.kDspine2Slots = parse_after(at(ri, f.cites["rt_kDspine2Slots"]), "= ");
    c("rt_kDspine2HybridMaxRows", ri, "constexpr uint32_t kDspine2HybridMaxRows = 16;");
    f.kDspine2HybridMaxRows = parse_after(at(ri, f.cites["rt_kDspine2HybridMaxRows"]), "= ");
    c("rt_kDspine2MaxP1", ri, "constexpr size_t kDspine2MaxP1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;");
    f.kDspine2MaxP1 = f.kDspine2Slots * f.kDspine2Block * f.kDspine2Pass1TopK;
    c("rt_kMaxDraftBlock", ri, "constexpr uint32_t kMaxDraftBlock = 8;");
    f.kMaxDraftBlock = parse_after(at(ri, f.cites["rt_kMaxDraftBlock"]), "= ");
    c("rt_kSpecBatchRows", ri, "constexpr uint32_t kSpecBatchRows = 576;");
    f.kSpecBatchRows = parse_after(at(ri, f.cites["rt_kSpecBatchRows"]), "= ");
    c("rt_kSpecMaxDrafts", ri, "constexpr uint32_t kSpecMaxDrafts = 512;");
    f.kSpecMaxDrafts = parse_after(at(ri, f.cites["rt_kSpecMaxDrafts"]), "= ");
    c("rt_kSpecMaxRows", ri, "constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;");
    f.kSpecMaxRows = f.kSpecMaxDrafts + 1;
    c("rt_kDraftBackoffEma", ri, "constexpr float kDraftBackoffEma = 1.25f;");
    f.kDraftBackoffEma = parse_double_after(at(ri, f.cites["rt_kDraftBackoffEma"]), "= ");
    c("rt_kDraftBackoffRejects", ri, "constexpr unsigned kDraftBackoffRejects = 3;");
    f.kDraftBackoffRejects = parse_after(at(ri, f.cites["rt_kDraftBackoffRejects"]), "= ");
    c("rt_kDraftProbeSteps", ri, "constexpr uint16_t kDraftProbeSteps = 4;");
    f.kDraftProbeSteps = parse_after(at(ri, f.cites["rt_kDraftProbeSteps"]), "= ");
    c("rt_kSpecSlots", ri, "constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;");
    c("hdr_HM_STEP_MAX_SLOTS", hdr, "#define HM_STEP_MAX_SLOTS 256u");
    f.kSpecSlots = parse_after(at(hdr, f.cites["hdr_HM_STEP_MAX_SLOTS"]), "#define HM_STEP_MAX_SLOTS ");
    c("rt_kVocab", ri, "constexpr int kVocab = 129280;");
    f.kVocab = parse_after(at(ri, f.cites["rt_kVocab"]), "= ");
    c("rt_kMtpBlock", ri, "constexpr int kMtpBlock = 5;");
    f.kMtpBlock = parse_after(at(ri, f.cites["rt_kMtpBlock"]), "= ");
    c("rt_kDflyRows", ri, "constexpr unsigned kDflyRows = 6;");
    f.kDflyRows = parse_after(at(ri, f.cites["rt_kDflyRows"]), "= ");
    c("rt_Dspine2Batch_add", ri, "if (size == kDspine2Slots || !s.count || s.count > kDspine2Block) return false;");
    c("rt_Dspine2Batch_rows", ri, "unsigned rows() const { return size * kDspine2Rows; }");
    c("rt_draft_cap", ri, "uint32_t draft_cap(unsigned active, bool adaptive,");
    c("rt_draft_cap_early", ri, "if (!adaptive || active <= 1) return kSpecMaxDrafts;");
    c("rt_draft_cap_probe", ri, "const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;");
    c("rt_draft_cap_suffix_cap", ri, "return active <= max_active ? kSpecMaxDrafts : 16u;");
    c("rt_draft_cap_limit", ri, "unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);");
    c("rt_draft_cap_ema_low", ri, "if (ema_accept < 1.75f) return std::min(limit, 1u);");
    c("rt_draft_cap_ema_mid", ri, "if (ema_accept <= 2.3f) return std::min(limit, 2u);");
    c("rt_draft_cap_ema_hi", ri, "return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));");
    c("rt_draft_cap_probe_ret", ri, "return probe_due ? 1u : 0u;");

    // Parse literals from extracted draft_cap lines.
    {
        const std::string &lprobe = at(ri, f.cites["rt_draft_cap_probe_ret"]);
        f.probe_k = parse_after(lprobe, "? ");
        const std::string &lsc = at(ri, f.cites["rt_draft_cap_suffix_cap"]);
        f.suffix_multi_cap = parse_after(lsc, ": ");
        const std::string &llow = at(ri, f.cites["rt_draft_cap_ema_low"]);
        f.ema_low_thresh = parse_double_after(llow, "ema_accept < ");
        f.ema_low_k = parse_after(llow, "std::min(limit, ");
        const std::string &lmid = at(ri, f.cites["rt_draft_cap_ema_mid"]);
        f.ema_mid_thresh = parse_double_after(lmid, "ema_accept <= ");
        f.ema_mid_k = parse_after(lmid, "std::min(limit, ");
        const std::string &lhi = at(ri, f.cites["rt_draft_cap_ema_hi"]);
        f.ema_min_k = parse_after(lhi, "std::max(");
        f.ema_mult = parse_double_after(lhi, "ema_accept * ");
    }

    // Engine field defaults.
    c("rt_default_suffix", ri, "uint32_t suffix_limit = 128, suffix_min = 4;");
    f.suffix_limit = parse_after(at(ri, f.cites["rt_default_suffix"]), "= ");
    f.suffix_min = parse_after(at(ri, f.cites["rt_default_suffix"]), ", suffix_min = ");
    c("rt_default_dspine2_k", ri, "uint32_t dspine2_k = kDspine2Block;");
    f.dspine2_k = f.kDspine2Block;
    c("rt_default_dspine2_min_cum_prob", ri, "float dspine2_min_cum_prob = 0.30f;");
    f.dspine2_min_cum_prob = parse_double_after(at(ri, f.cites["rt_default_dspine2_min_cum_prob"]), "= ");
    c("rt_default_dspine2_batch_save", ri, "bool dspine2_batch_save = false;");
    f.dspine2_batch_save = at(ri, f.cites["rt_default_dspine2_batch_save"]).find("= true") != std::string::npos;
    c("rt_default_spec", ri, "uint32_t spec_max_active = 3, spec_multi_k = 2;");
    f.spec_max_active = parse_after(at(ri, f.cites["rt_default_spec"]), "= ");
    f.spec_multi_k = parse_after(at(ri, f.cites["rt_default_spec"]), ", spec_multi_k = ");
    c("rt_default_cp_graph", ri, "bool yoco_skip = true, pair_qkv = true, cp_graph = false, tier1_fusions = false;");
    f.cp_graph = at(ri, f.cites["rt_default_cp_graph"]).find("cp_graph = true") != std::string::npos;
    c("rt_default_rdma_zero", ri, "bool pingpong = true, rdma_zero_copy = true;");
    f.rdma_zero_copy = at(ri, f.cites["rt_default_rdma_zero"]).find("rdma_zero_copy = true") != std::string::npos;
    c("rt_default_graphs_adaptive", ri, "bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;");
    f.hip_graphs = at(ri, f.cites["rt_default_graphs_adaptive"]).find("hip_graphs = true") != std::string::npos;
    f.adaptive = at(ri, f.cites["rt_default_graphs_adaptive"]).find("adaptive = true") != std::string::npos;

    // Engine runtime_options env names/ranges.
    std::map<std::string, uint64_t> vals = {
        {"kDspine2Block", f.kDspine2Block}, {"kSpecSlots", f.kSpecSlots},
        {"kMaxDraftBlock", f.kMaxDraftBlock}, {"kSpecMaxDrafts", f.kSpecMaxDrafts},
        {"kMtpBlock", f.kMtpBlock}};
    for (const char *env : {"HALOMESH_DSPINE2_K", "HALOMESH_SPEC_MAX_ACTIVE", "HALOMESH_SPEC_MULTI_K",
                            "HALOMESH_SUFFIX_MAX_K", "HALOMESH_SUFFIX_MIN_MATCH",
                            "HALOMESH_HIP_GRAPHS", "HALOMESH_CP_GRAPH",
                            "HALOMESH_BATCH_SPEC_ADAPTIVE", "HALOMESH_RDMA_ZEROCOPY"}) {
        auto [name, range] = EnvParse::parse_number_line(eng, env, vals);
        f.env_ranges[name] = range;
    }
    c("eng_mr_ffn_parse", eng, "!parse_mr_ffn_mode(std::getenv(\"HALOMESH_MULTIRUN_FFN_GRAPHS\"), mr_ffn) ||");
    c("mrg_parse_mr", mrg, "// Strict allowlist parser for HALOMESH_MULTIRUN_FFN_GRAPHS (unset -> 0, \"0\", \"1\", \"2\").");
    c("mrg_parse_mr_body", mrg, "if (value[0] >= '0' && value[0] <= '2' && value[1] == '\\0') {");
    c("eng_dspine2_min_prob_env", eng, "if (const char *value = std::getenv(\"HALOMESH_DSPINE2_MIN_CUM_PROB\")) {");
    c("eng_dspine2_batch_save_env", eng, "if (!dspine2_save_batch::parse_bool_flag(std::getenv(\"HALOMESH_DSPINE2_BATCH_SAVE\"),");

    // Loader mutual exclusion and DSpine2 activation.
    c("loader_dfly_index", loader, "const char *dfly_index = std::getenv(\"HALOMESH_DFLY_INDEX\");");
    c("loader_ds2_index", loader, "const char *ds2_index = std::getenv(\"HALOMESH_DSPINE2_INDEX\");");
    c("loader_mutex", loader, "if (dfly_index && ds2_index) return HM_ENGINE_E_INVALID;");
    c("loader_use_ds2", loader, "const bool use_dspine2 = ds2_index != nullptr;");
    c("loader_bind_ds2", loader, "const bool bound = use_dspine2 ? bind_dspine2(w, e.cfg.rank) : bind_dfly(w, e.cfg.rank);");
    c("eng_cp_graph_gate", eng, "if (!e.hip_graphs || !e.rdma_zero_copy || rc.slots < 2 || !replicated_decode(e.w))");
    c("eng_hip_graphs_branch", eng, "} else if (e.hip_graphs) {");
    c("eng_mr_ffn_branch", eng, "if (e.multirun_ffn_graphs) {");

    // dspine2 merge call sites and predicates.
    c("dsp_default_ordered", dsp, "bool ordered = true, bool already_synced = false) {");
    c("dsp_allgather_n", dsp, "const size_t n = size_t(rows) * k;");
    c("dsp_allgather_per_rank", dsp, "const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));");
    c("dsp_allgather_cap", dsp, "if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)");
    c("dsp_allgather_merge_call", dsp, "dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,");
    c("dsp_ordered_site", dsp, "st = dspine2_allgather_topk(e, e.tmp_u32,");
    c("dsp_ordered_args", dsp, "snd_rows, kDspine2TopM, e.dspine2_merged_ids_pin,");
    c("dsp_snd_rows", dsp, "const uint32_t snd_rows = bs * (kDspine2Block - 1);");
    c("dsp_spine_loop", dsp, "const bool has_spine = (stage == 1u || stage == 2u);");
    c("dsp_spine_call", dsp, "st = dspine2_spine_hop(e, batch, stage - 1u, cur, e.hc_attn24, e.img_embed);");
    c("dsp_unordered_k", dsp, "const uint32_t k_cand = kDspine2Pass1TopK;");
    c("dsp_unordered_site", dsp, "st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,");
    c("dsp_unordered_args", dsp, "e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);");
    c("dsp_fast_cap", dsp, "constexpr size_t cap = kDspine2Pass1TopK;");
    c("dsp_fast_n_valid", dsp, "const size_t n_valid = 3u * size_t(k_per_rank);");
    c("dsp_fast_elig", dsp, "if (k_per_rank > cap || k_out > cap || k_out >= n_valid) return start;");
    c("dsp_fast_exceptional", dsp, "exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u) |");
    c("dsp_fast_exceptional2", dsp, "uint32_t(exp == 0u && mant != 0u);");
    c("dsp_fast_return_row", dsp, "if (exceptional) return r;");
    c("dsp_merge_run", dsp, "if (ordered || k_out <= 64u || start == rows) return start;");
    c("dsp_merge_loop", dsp, "for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {");
    c("dsp_fast_call", dsp, "return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,");
    c("dsp_topk_k_eff", rops, "const uint32_t k_eff = n_local < k ? n_local : k;");
    c("dsp_topk_isfinite", rops, "if (!isfinite(v)) hm::reject(err);");
    c("dsp_topk_sentinel", rops, "ids_out[i] = UINT32_MAX;");
    c("dsp_topk_sentinel_val", rops, "vals_out[i] = -INFINITY;");
    f.kout_fast_floor = parse_after(at(dsp, f.cites["dsp_merge_run"]), "k_out <= ");
    f.fast_rank_mult = parse_after(at(dsp, f.cites["dsp_fast_n_valid"]), "n_valid = ");

    // spec.cpp planner facts.
    c("spec_greedy", spec, "bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }");
    c("spec_pack_skip", spec, "if (!k || s->suffix_hit) continue;");
    c("spec_pack_slot", spec, "slot = {batch.rows, k, anchor, unsigned(s->slot), s->processed};");
    c("spec_plan_suffix", spec, "if (e.suffix_limit) {");
    c("spec_plan_seed", spec, "apply_external_seed(e,*s,std::min(e.suffix_limit,remaining))) continue;");
    c("spec_plan_ngram", spec, "if (n >= 6 || (n >= 4 && s->ema_accept < float(n))) {");
    c("spec_plan_k1", spec, "unsigned k = std::min({remaining,s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k),");
    c("spec_plan_k2", spec, "e.w.dfly ? kDflyRows-1 : (e.w.dspine2 ? e.dspine2_k : e.dspark_k)});");
    c("spec_plan_guard1", spec, "if (!k || (e.w.dfly && s->processed+kDflyRows > HM_CONTEXT_MAX) ||");
    c("spec_plan_guard2", spec, "(e.w.dspine2 && s->processed+kDspine2Rows > HM_CONTEXT_MAX)) continue;");
    c("spec_plan_pack", spec, "pack_drafts(requests, quotas, batch, bool(e.w.dspine2));");
    c("spec_plan_defer", spec, "auto st = plan_drafts(e, requests, active, batch, e.suffix_limit ? step : 0);");
    c("spec_resolve_learned", spec, "bool learned = !slot.kind && !slot.draft_source && slot.token_count > 1;");
    c("spec_resolve_deferred", spec, "if (slot.deferred != (learned && e.suffix_limit)) return HM_ENGINE_E_PROTOCOL;");
    c("spec_run_greedy", spec, "for (bool greedy : {true, false}) {");
    c("spec_run_group_skip", spec, "if (spec_greedy(seq.sp) != greedy) continue;");
    c("spec_run_group_add", spec, "if (!group.add(s, prev ? seq.dfly_prev_x_norm : nullptr,");
    c("spec_run_chunk", spec, "if (group.size == kDspine2Slots) {");
    c("spec_run_call1", spec, "dspine2_draft_batch(e, group, greedy, step, active, &budget);");
    {
        int first = find_line(spec, "dspine2_draft_batch(e, group, greedy, step, active, &budget);");
        int second = -1;
        for (size_t i = size_t(first); i < spec.lines.size(); ++i)
            if (spec.lines[i].find("dspine2_draft_batch(e, group, greedy, step, active, &budget);") != std::string::npos) {
                second = int(i + 1);
                break;
            }
        if (second < 0) throw std::runtime_error("second dspine2_draft_batch call not found");
        f.cites["spec_run_call2"] = second;
    }
    c("fwd_resolve_gate", fwd, "if (plan.spec_verify && e.suffix_limit) {");
    c("fwd_resolve_call", fwd, "auto st = resolve_drafts(e, plan);");
    c("fwd_propose", fwd, "auto status = propose_batch(e, {requests,pending}, next_active, plan.step_id);");
    c("fwd_batch_draft", fwd, "const bool batch_draft = decodes <= kSpecSlots &&");
    c("eng_batch_draft_counts", eng, "static hm_engine_status_t batch_draft_counts(Engine &e, const hm_step_batch_t &batch,");
    c("eng_single_verify", eng, "(s->sp.flags & 1u) && s->available_drafts() > 0)) {");
    c("eng_deferred", eng, "plan.slots[slot_index].deferred = count > 1 && s->offer.count && !meta.draft_source;");
    c("spec_flags_gate", spec, "if (s->finished || !(s->sp.flags & 1u) || s->processed >= HM_CONTEXT_MAX-1) continue;");

    // Gather byte facts.
    c("coll_allgather_eq", coll, "hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes,");
    c("coll_allgather_cap", coll, "per_rank_bytes * 3u > HM_RDMA_MAX_PAYLOAD_BYTES)");
    c("coll_allgather_offsets", coll, "size_t offsets[3] = {0u, per_rank_bytes, 2u * per_rank_bytes};");
    c("coll_allgather_local_copy", coll, "std::memcpy(out + offsets[e.cfg.rank], local_src, per_rank_bytes);");
    c("coll_allgather_call", coll, "auto rc = hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, bytes,");
    c("rdma_world", rdhdr, "#define HM_RDMA_WORLD_SIZE 3u");
    c("rdma_links", rdhdr, "#define HM_RDMA_LINKS 2u");
    c("rdma_max_payload", rdhdr, "#define HM_RDMA_MAX_PAYLOAD_BYTES (80ULL * 1024ULL * 1024ULL) /* pp4096 fp32 */");
    f.rdma_world = parse_after(at(rdhdr, f.cites["rdma_world"]), "#define HM_RDMA_WORLD_SIZE ");
    f.rdma_links = parse_after(at(rdhdr, f.cites["rdma_links"]), "#define HM_RDMA_LINKS ");
    f.rdma_max_payload = 80ULL * 1024ULL * 1024ULL;
    c("rdma_exchange", rdfab, "static hm_transport_status_t exchange_byte_slices(");
    c("rdma_tx_copy", rdfab, "std::memcpy(tx, local_src, own_len);");
    c("rdma_rx_copy", rdfab, "rx_slot_ptr(engine, i, wire_slot), rank_bytes[peer]);");
    c("rdma_own_memmove", rdfab, "std::memmove(dst + rank_offsets[local_rank], local_src, own_len);");
    {
        int ex = find_line(rdfab, "static hm_transport_status_t exchange_byte_slices(");
        int ln = -1;
        for (size_t i = size_t(ex); i < rdfab.lines.size(); ++i)
            if (rdfab.lines[i].find("for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {") != std::string::npos) {
                ln = int(i + 1);
                break;
            }
        if (ln < 0) throw std::runtime_error("rdma link loop not found after exchange_byte_slices");
        f.cites["rdma_loop_links"] = ln;
    }
    c("rdma_wire_bytes_begin", rdfab, "if (total_bytes > max_payload) {");

    // H control-plane facts.
    c("h_suffix_default", hsched, "pub const DEFAULT_SUFFIX_MAX_K: u32 = 128;");
    f.h_suffix_default = parse_after(at(hsched, f.cites["h_suffix_default"]), "= ");
    c("h_suffix_max", hsched, "pub const MAX_SUFFIX_K: u32 = 512;");
    f.h_suffix_max = parse_after(at(hsched, f.cites["h_suffix_max"]), "= ");
    c("h_spec_default", hmain, "let spec_enabled = parse_bool_env(\"HALOMESH_SPEC_ENABLED\")?.unwrap_or(false);");
    f.h_spec_default = at(hmain, f.cites["h_spec_default"]).find("unwrap_or(true)") != std::string::npos;
    c("h_mixed_default", hmain, "let mixed_batch = parse_bool_env(\"HALOMESH_MIXED_BATCH\")?.unwrap_or(true);");
    f.h_mixed_default = at(hmain, f.cites["h_mixed_default"]).find("unwrap_or(true)") != std::string::npos;
    c("h_max_batch", hffi, "pub const DEFAULT_MAX_BATCH_SEQS: usize = 64;");
    f.h_max_batch = parse_after(at(hffi, f.cites["h_max_batch"]), "= ");
    c("h_seed_gate", hffi, "if std::env::var(\"HALOMESH_SUFFIX_MAX_K\").is_ok_and(|value| value.parse::<u32>() == Ok(0)) {");
    c("h_seed_gate2", hffi, "ext.seed_drafts = None;");
    c("h_supports_seed", hffi, "self.spec_enabled && self.ext.seed_drafts.is_some()");
    c("h_flags", hffi, "flags: u32::from(self.spec_enabled),");
    c("h_decode_kind", hffi, "slot.kind = HM_STEP_KIND_DECODE;");
    c("h_decode_flags", hffi, "slot.flags = HM_STEP_FLAG_EMIT;");
    c("h_seed_fn", hffi, "fn seed_drafts_for(&mut self, seq: &ActiveSeq, active_decodes: usize, wide: bool) {");
    c("h_wire_temp", hwire, "let temperature = request.temperature.unwrap_or(1.0);");
    f.h_temp_default = parse_double_after(at(hwire, f.cites["h_wire_temp"]), "unwrap_or(");
    c("h_wire_temp_range", hwire, "if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {");
    f.h_tempmax = 2.0;
    c("h_wire_topp", hwire, "let top_p = request.top_p.unwrap_or(1.0);");
    f.h_topp_default = parse_double_after(at(hwire, f.cites["h_wire_topp"]), "unwrap_or(");
    c("h_wire_topp_range", hwire, "if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {");
    f.h_topp_min = 0.0;
    f.h_topp_max = 1.0;
    c("h_wire_topk", hwire, "let top_k = request.top_k.unwrap_or(0);");
    f.h_topk_default = parse_after(at(hwire, f.cites["h_wire_topk"]), "unwrap_or(");
    c("h_wire_topk_range", hwire, "if top_k > 129_280 {");
    f.h_topk_max = 129280;
    // H EcoSpec depth is not wired to live backend: no call in ffi/http/scheduler/main.
    c("h_eco_def", hspec, "pub fn eco_spec_select(");
    for (const auto &[name, src] : std::vector<std::pair<std::string, const Src *>>{
             {"ffi", &hffi}, {"wire", &hwire}, {"main", &hmain}, {"scheduler", &hsched}}) {
        for (const auto &l : src->lines) {
            if (l.find("eco_spec_select(") != std::string::npos)
                throw std::runtime_error("EcoSpec unexpectedly wired in " + name);
        }
    }
    // Graph controls must not appear in dspine2.cpp.
    for (const char *tok : {"hip_graphs", "cp_graph", "multirun_ffn"}) {
        if (slurp(rt + "dspine2.cpp").find(tok) != std::string::npos)
            throw std::runtime_error(std::string("graph control affects dspine2.cpp: ") + tok);
    }
    return f;
}

struct Config {
    bool dspine2_loaded = true;
    bool dfly_loaded = false;
    bool spec_enabled = true;  // H HALOMESH_SPEC_ENABLED -> sp.flags bit0
    uint64_t dspine2_k = 0;
    double dspine2_min_cum_prob = 0;
    bool dspine2_batch_save = false;
    bool adaptive = true;
    uint64_t spec_max_active = 0;
    uint64_t spec_multi_k = 0;
    uint64_t suffix_limit = 0;
    uint64_t suffix_min = 0;
    bool hip_graphs = true;
    bool cp_graph = false;
    uint64_t mr_ffn_graphs = 0;
    bool rdma_zero_copy = true;
    std::string name;
};

Config default_config(const Facts &f) {
    Config c;
    c.dspine2_k = f.dspine2_k;
    c.dspine2_min_cum_prob = f.dspine2_min_cum_prob;
    c.dspine2_batch_save = f.dspine2_batch_save;
    c.adaptive = f.adaptive;
    c.spec_max_active = f.spec_max_active;
    c.spec_multi_k = f.spec_multi_k;
    c.suffix_limit = f.suffix_limit;
    c.suffix_min = f.suffix_min;
    c.hip_graphs = f.hip_graphs;
    c.cp_graph = f.cp_graph;
    c.mr_ffn_graphs = 0;
    c.rdma_zero_copy = f.rdma_zero_copy;
    c.spec_enabled = true; // H default is false; profiles that run speculation set true
    c.name = "default_spec_on";
    return c;
}

void validate_config(const Facts &f, const Config &c) {
    if (c.dspine2_loaded && c.dfly_loaded)
        throw std::runtime_error("illegal: both DSpine2 and DFly loaded (loader.cpp:2038)");
    if (c.dspine2_k < 1 || c.dspine2_k > f.kDspine2Block)
        throw std::runtime_error("illegal: dspine2_k out of [1,kDspine2Block]");
    if (!(c.dspine2_min_cum_prob >= 0.0 && c.dspine2_min_cum_prob <= 1.0) ||
        !std::isfinite(c.dspine2_min_cum_prob))
        throw std::runtime_error("illegal: dspine2_min_cum_prob outside [0,1]");
    if (c.spec_max_active < 1 || c.spec_max_active > f.kSpecSlots)
        throw std::runtime_error("illegal: spec_max_active outside [1,kSpecSlots]");
    if (c.spec_multi_k > f.kMaxDraftBlock)
        throw std::runtime_error("illegal: spec_multi_k > kMaxDraftBlock");
    if (c.suffix_limit > f.kSpecMaxDrafts)
        throw std::runtime_error("illegal: suffix_limit > kSpecMaxDrafts");
    if (c.suffix_min < 4 || c.suffix_min > 12)
        throw std::runtime_error("illegal: suffix_min outside [4,12]");
    if (c.mr_ffn_graphs > 2)
        throw std::runtime_error("illegal: multirun_ffn_graphs outside {0,1,2}");
    if (c.cp_graph && !c.hip_graphs)
        throw std::runtime_error("illegal: cp_graph requires hip_graphs=1 (engine.cpp:1304)");
    if (c.cp_graph && !c.rdma_zero_copy)
        throw std::runtime_error("illegal: cp_graph requires rdma_zero_copy=1 (engine.cpp:1304)");
}

// Source-extracted planner state for one session.
struct Session {
    int depth = 0;             // explicit granted depth (grid) or -1 to derive from state
    double temperature = 0.0;  // H default is 1.0; set explicitly in scenarios
    double top_p = 1.0;
    uint64_t top_k = 0;
    bool suffix_hit = false;   // runtime ngram suffix hit
    bool external_seed = false; // H seeded suffix/template
    double ema_accept = 3.0;
    uint64_t reject_streak = 0;
    uint64_t backoff_steps = 0;
    uint64_t remaining = 1024; // context/out_remaining cap
};

bool spec_greedy(double temperature) { return !(temperature > 0.0); }

uint64_t draft_cap(const Facts &f, const Config &c, uint64_t active, const Session &s) {
    if (!c.adaptive || active <= 1) return f.kSpecMaxDrafts;
    const bool probe_due = s.backoff_steps % f.kDraftProbeSteps == f.kDraftProbeSteps - 1;
    const bool backed_off = s.reject_streak >= f.kDraftBackoffRejects ||
                            (s.reject_streak != 0 && s.ema_accept < f.kDraftBackoffEma);
    if (s.suffix_hit) {
        if (backed_off) return probe_due ? f.probe_k : 0u;
        return active <= c.spec_max_active ? f.kSpecMaxDrafts : f.suffix_multi_cap;
    }
    if (active > c.spec_max_active) return 0u;
    const uint64_t limit = std::min<uint64_t>(f.kMaxDraftBlock, c.spec_multi_k);
    if (!limit) return 0u;
    if (backed_off) return probe_due ? f.probe_k : 0u;
    if (s.ema_accept < f.ema_low_thresh) return std::min<uint64_t>(limit, f.ema_low_k);
    if (s.ema_accept <= f.ema_mid_thresh) return std::min<uint64_t>(limit, f.ema_mid_k);
    return std::min<uint64_t>(limit, std::max<uint64_t>(f.ema_min_k,
                                                        uint64_t(s.ema_accept * f.ema_mult)));
}

uint64_t derive_depth(const Facts &f, const Config &c, uint64_t active, const Session &s) {
    if (!c.dspine2_loaded || c.dfly_loaded || !c.spec_enabled) return 0;
    if (s.external_seed || s.suffix_hit) return 0; // learned DSpine2 skipped
    if (s.remaining == 0) return 0;
    const uint64_t drafter_k = c.dfly_loaded ? (f.kDflyRows - 1) : (c.dspine2_loaded ? c.dspine2_k : f.kMtpBlock);
    const uint64_t cap = draft_cap(f, c, active, s);
    return std::min<uint64_t>({s.remaining, cap, drafter_k});
}

void validate_session(const Facts &f, const Config &c, uint64_t active, const Session &s) {
    if (!std::isfinite(s.temperature) || s.temperature < 0.0 || s.temperature > f.h_tempmax)
        throw std::runtime_error("illegal: temperature outside [0,2] (wire.rs:238)");
    if (!std::isfinite(s.top_p) || !(s.top_p > f.h_topp_min && s.top_p <= f.h_topp_max))
        throw std::runtime_error("illegal: top_p outside (0,1] (wire.rs:242)");
    if (s.top_k > f.h_topk_max)
        throw std::runtime_error("illegal: top_k > 129280 (wire.rs:246)");
    if (s.depth < 0) throw std::runtime_error("illegal: negative depth");
    if (uint64_t(s.depth) > f.kMaxDraftBlock)
        throw std::runtime_error("illegal: depth > kMaxDraftBlock");
    if (uint64_t(s.depth) > c.dspine2_k)
        throw std::runtime_error("illegal: depth > dspine2_k");
    if ((s.external_seed || s.suffix_hit) && s.depth != 0)
        throw std::runtime_error("illegal: learned depth on suffix/external-seed session");
    if (s.depth > 0) {
        if (c.adaptive && active > c.spec_max_active)
            throw std::runtime_error("illegal: adaptive active>spec_max_active grants 0 learned drafts");
        if (c.adaptive && active > 1) {
            uint64_t limit = std::min<uint64_t>(f.kMaxDraftBlock, c.spec_multi_k);
            if (uint64_t(s.depth) > limit)
                throw std::runtime_error("illegal: depth > min(kMaxDraftBlock,spec_multi_k) for active>1");
        }
        if (c.adaptive && active <= 1 && uint64_t(s.depth) > std::min<uint64_t>(c.dspine2_k, f.kSpecMaxDrafts))
            throw std::runtime_error("illegal: depth > solo drafter cap");
    }
}

struct BatchCall {
    uint64_t bs = 0;
    std::vector<uint64_t> depths;
    bool greedy = true;
};

struct ScenarioResult {
    std::vector<BatchCall> calls;
    std::string phase;
    std::string reason;
};

std::vector<Session> materialize(const Facts &f, const Config &c, const std::vector<Session> &sessions,
                                 uint64_t active) {
    std::vector<Session> eff = sessions;
    for (auto &s : eff)
        if (s.depth < 0) s.depth = int(derive_depth(f, c, active, s));
    return eff;
}

ScenarioResult build_calls(const Facts &f, const Config &c, const std::vector<Session> &sessions,
                           uint64_t active) {
    ScenarioResult r;
    if (!c.dspine2_loaded) {
        r.reason = c.dfly_loaded ? "dfly_loaded_no_dspine2_call" : "dspine2_not_loaded";
        return r;
    }
    if (!c.spec_enabled) {
        r.reason = "H_SPEC_ENABLED_false_flags_bit0_clear";
        return r;
    }
    std::vector<Session> effective = materialize(f, c, sessions, active);
    // Explicit depths are granted drafts; validate against source predicates.
    for (const auto &s : effective) validate_session(f, c, active, s);
    uint64_t demand = 0;
    for (const auto &s : effective) {
        uint64_t d = uint64_t(s.depth);
        if (d > 0) demand += d;
    }
    uint64_t budget = f.kSpecBatchRows - std::max<uint64_t>(active, effective.size());
    if (demand > budget) throw std::runtime_error("illegal: total draft demand exceeds kSpecBatchRows budget");

    std::vector<std::pair<uint64_t, bool>> eligible;
    for (size_t i = 0; i < effective.size(); ++i) {
        const auto &s = effective[i];
        uint64_t d = uint64_t(s.depth);
        if (s.external_seed || s.suffix_hit) d = 0;
        if (d == 0) continue;
        if (d > f.kDspine2Block) throw std::runtime_error("illegal: DSpine2Batch add rejects count>kDspine2Block");
        eligible.push_back({d, spec_greedy(s.temperature)});
    }
    if (eligible.empty()) {
        r.phase = "none";
        r.reason = "no_learned_drafts_eligible";
        return r;
    }
    r.phase = c.suffix_limit != 0
                  ? "resolve_drafts@forward_execute_start(deferred offers)"
                  : "propose_batch@forward_execute_end(immediate pack)";
    for (bool greedy : {true, false}) {
        std::vector<uint64_t> depths;
        for (const auto &[d, g] : eligible)
            if (g == greedy) depths.push_back(d);
        for (size_t i = 0; i < depths.size(); i += f.kDspine2Slots) {
            BatchCall bc;
            bc.greedy = greedy;
            size_t n = std::min<size_t>(f.kDspine2Slots, depths.size() - i);
            bc.bs = n;
            bc.depths.assign(depths.begin() + long(i), depths.begin() + long(i + n));
            r.calls.push_back(bc);
        }
    }
    return r;
}

struct MergeShape {
    uint64_t rows = 0, k_per_rank = 0, k_out = 0;
    bool ordered = true;
};

bool fast_eligible(const Facts &f, const MergeShape &m) {
    if (m.ordered || m.k_out <= f.kout_fast_floor) return false;
    const uint64_t cap = f.kDspine2Pass1TopK;
    const uint64_t n_valid = f.fast_rank_mult * m.k_per_rank;
    return !(m.k_per_rank > cap || m.k_out > cap || m.k_out >= n_valid);
}

enum class InputClass { NormalFinite, SubnormalMid, SentinelPaddingAllRows, HighIdMid, NonfiniteMid, Alternating };

bool row_exceptional(InputClass ic, uint64_t r, uint64_t rows) {
    switch (ic) {
        case InputClass::NormalFinite: return false;
        case InputClass::SubnormalMid: return rows > 1 && r == rows / 2;
        case InputClass::SentinelPaddingAllRows: return true;
        case InputClass::HighIdMid: return rows > 1 && r == rows / 2;
        case InputClass::NonfiniteMid: return rows > 1 && r == rows / 2;
        case InputClass::Alternating: return (r % 2) == 1;
    }
    return false;
}

struct MergeEval {
    bool fast_called = false;
    bool fast_width_eligible = false;
    uint64_t fast_invocations = 0;
    uint64_t fast_rows = 0;
    uint64_t generic_rows = 0;
    uint64_t fast_to_generic = 0;
    uint64_t generic_to_fast = 0;
    std::string path;
    std::string transition;
};

MergeEval eval_merge(const Facts &f, const MergeShape &m, InputClass ic) {
    MergeEval ev;
    ev.fast_width_eligible = fast_eligible(f, m);
    auto merge_run = [&](uint64_t start) -> uint64_t {
        if (m.ordered || m.k_out <= f.kout_fast_floor || start == m.rows) return start;
        ev.fast_called = true;
        ++ev.fast_invocations;
        if (!ev.fast_width_eligible) return start;
        for (uint64_t r = start; r < m.rows; ++r) {
            if (row_exceptional(ic, r, m.rows)) {
                ++ev.fast_to_generic;
                return r;
            }
            ++ev.fast_rows;
        }
        return m.rows;
    };
    uint64_t r = merge_run(0);
    if (r == m.rows) {
        ev.path = "Y20_fast_all_rows";
        ev.transition = "fast(0..rows-1)->done";
        return ev;
    }
    std::ostringstream tr;
    tr << "start";
    bool first = true;
    while (r < m.rows) {
        ++ev.generic_rows;
        if (first) {
            tr << "->generic(" << r << ")";
            first = false;
        } else {
            tr << ",generic(" << r << ")";
        }
        uint64_t next = merge_run(r + 1);
        if (next > r + 1) {
            ++ev.generic_to_fast;
            tr << "->fast(" << (r + 1) << ".." << (next - 1) << ")";
        } else if (next == r + 1) {
            tr << "->fast_immediate(" << next << ")";
        }
        r = next;
    }
    tr << "->done";
    ev.transition = tr.str();
    if (!ev.fast_called)
        ev.path = m.ordered ? "generic_all(ordered=true)" : "generic_all(k_out<=64)";
    else if (!ev.fast_width_eligible)
        ev.path = "generic_all(fast_width_predicate_false)";
    else if (ev.fast_rows == 0 && ev.generic_rows == m.rows)
        ev.path = "generic_all(all_rows_exceptional)";
    else
        ev.path = "Y20_fast_with_generic_fallback";
    return ev;
}

struct BatchBytes {
    uint64_t ordered_calls = 0, unordered_calls = 0;
    uint64_t ordered_rows = 0, unordered_rows = 0;
    uint64_t ordered_k = 0, unordered_k = 0;
    uint64_t per_rank_ordered = 0, per_rank_unordered = 0;
    uint64_t gather_per_rank = 0, gather_buf_3x = 0;
    uint64_t wire_unique = 0, wire_tx_per_rank = 0, wire_rx_per_rank = 0;
    uint64_t d2h = 0, host_copy = 0, out_bytes = 0;
};

BatchBytes batch_bytes(const Facts &f, uint64_t bs) {
    BatchBytes b;
    b.ordered_calls = 2; // stage 1 and stage 2 spine hops
    b.unordered_calls = 1;
    b.ordered_rows = bs * (f.kDspine2Block - 1);
    b.unordered_rows = bs * f.kDspine2Rows;
    b.ordered_k = f.kDspine2TopM;
    b.unordered_k = f.kDspine2Pass1TopK;
    const uint64_t entry_bytes = 8; // sizeof(uint32_t)+sizeof(float), verified source
    b.per_rank_ordered = b.ordered_rows * b.ordered_k * entry_bytes;
    b.per_rank_unordered = b.unordered_rows * b.unordered_k * entry_bytes;
    b.gather_per_rank = b.ordered_calls * b.per_rank_ordered + b.unordered_calls * b.per_rank_unordered;
    b.gather_buf_3x = f.rdma_world * b.gather_per_rank;
    b.wire_unique = f.rdma_world * f.rdma_links * b.gather_per_rank;
    b.wire_tx_per_rank = f.rdma_links * b.gather_per_rank;
    b.wire_rx_per_rank = f.rdma_links * b.gather_per_rank;
    b.d2h = b.gather_per_rank;
    // allgather_equal local memcpy + exchange memmove + tx memcpy + 2 peer rx memcpy
    // + post-gather rank_ids/rank_vals copy (3*per_rank).
    b.host_copy = (1 + 1 + 1 + f.rdma_links + f.rdma_world) * b.gather_per_rank;
    b.out_bytes = b.gather_per_rank;
    return b;
}

struct ShapeValidator {
    const Facts &f;
    bool strict_runtime = true;
    void validate_merge(const MergeShape &m) const {
        if (m.rows == 0) throw std::runtime_error("illegal: rows=0");
        if (m.k_per_rank == 0 || m.k_out == 0) throw std::runtime_error("illegal: zero k");
        if (m.k_per_rank > f.kDspine2Pass1TopK)
            throw std::runtime_error("illegal: k_per_rank > kDspine2Pass1TopK");
        if (m.k_out > f.kDspine2Pass1TopK)
            throw std::runtime_error("illegal: k_out > kDspine2Pass1TopK");
        if (m.k_out >= f.fast_rank_mult * m.k_per_rank)
            throw std::runtime_error("illegal: k_out >= 3*k_per_rank (no boundary winner)");
        if (!strict_runtime) return;
        if (m.ordered) {
            if (m.k_per_rank != f.kDspine2TopM || m.k_out != f.kDspine2TopM)
                throw std::runtime_error("unreachable: ordered production merge is k=kDspine2TopM=16");
            if (m.rows % (f.kDspine2Block - 1) != 0)
                throw std::runtime_error("unreachable: ordered rows != 7*bs");
            uint64_t bs = m.rows / (f.kDspine2Block - 1);
            if (bs < 1 || bs > f.kDspine2Slots)
                throw std::runtime_error("unreachable: ordered bs outside 1..kDspine2Slots");
        } else {
            if (m.k_per_rank != f.kDspine2Pass1TopK || m.k_out != f.kDspine2Pass1TopK)
                throw std::runtime_error("unreachable: unordered pass1 merge is k=kDspine2Pass1TopK=1024");
            if (m.rows % f.kDspine2Rows != 0)
                throw std::runtime_error("unreachable: unordered rows != 8*bs");
            uint64_t bs = m.rows / f.kDspine2Rows;
            if (bs < 1 || bs > f.kDspine2Slots)
                throw std::runtime_error("unreachable: unordered bs outside 1..kDspine2Slots");
        }
    }
    void validate_sessions(const Config &c, const std::vector<Session> &s) const {
        if (s.empty() || s.size() > f.kSpecSlots)
            throw std::runtime_error("illegal: sessions outside 1..kSpecSlots");
        for (const auto &x : s) validate_session(f, c, s.size(), x);
    }
};

struct Totals {
    uint64_t dspine2_calls = 0, ordered_merges = 0, unordered_merges = 0;
    uint64_t gather_per_rank = 0, gather_buf = 0, wire_unique = 0, wire_tx = 0, wire_rx = 0;
    uint64_t d2h = 0, host_copy = 0, out_bytes = 0;
    uint64_t fast_rows = 0, generic_rows = 0, fast_to_generic = 0, generic_to_fast = 0;
    std::string bs_list, pass1_rows_list, ordered_rows_list, path_summary, transitions;
};

Totals compute_totals(const Facts &f, const ScenarioResult &sr, InputClass ic) {
    Totals t;
    t.dspine2_calls = sr.calls.size();
    std::ostringstream bs, p1r, orr, paths, trans;
    for (size_t i = 0; i < sr.calls.size(); ++i) {
        const auto &bc = sr.calls[i];
        if (i) {
            bs << "+";
            p1r << "+";
            orr << "+";
        }
        bs << bc.bs;
        MergeShape u{bc.bs * f.kDspine2Rows, f.kDspine2Pass1TopK, f.kDspine2Pass1TopK, false};
        MergeShape o{bc.bs * (f.kDspine2Block - 1), f.kDspine2TopM, f.kDspine2TopM, true};
        p1r << u.rows;
        orr << o.rows;
        BatchBytes b = batch_bytes(f, bc.bs);
        t.ordered_merges += b.ordered_calls;
        t.unordered_merges += b.unordered_calls;
        t.gather_per_rank += b.gather_per_rank;
        t.gather_buf += b.gather_buf_3x;
        t.wire_unique += b.wire_unique;
        t.wire_tx += b.wire_tx_per_rank;
        t.wire_rx += b.wire_rx_per_rank;
        t.d2h += b.d2h;
        t.host_copy += b.host_copy;
        t.out_bytes += b.out_bytes;
        MergeEval eu = eval_merge(f, u, ic);
        MergeEval eo = eval_merge(f, o, ic);
        t.fast_rows += eu.fast_rows + eo.fast_rows;
        t.generic_rows += eu.generic_rows + eo.generic_rows;
        t.fast_to_generic += eu.fast_to_generic + eo.fast_to_generic;
        t.generic_to_fast += eu.generic_to_fast + eo.generic_to_fast;
        if (i) {
            paths << "|";
            trans << "|";
        }
        paths << "ord:" << eo.path << ",unord:" << eu.path;
        trans << "ord:" << eo.transition << ",unord:" << eu.transition;
    }
    t.bs_list = bs.str();
    t.pass1_rows_list = p1r.str();
    t.ordered_rows_list = orr.str();
    t.path_summary = paths.str();
    t.transitions = trans.str();
    return t;
}

std::string depths_str(const std::vector<Session> &s) {
    std::ostringstream o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) o << ";";
        o << s[i].depth;
    }
    return o.str();
}

std::string temps_str(const std::vector<Session> &s) {
    std::ostringstream o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) o << ";";
        o << (spec_greedy(s[i].temperature) ? "G" : "S");
    }
    return o.str();
}

void print_facts(const Facts &f) {
    std::cout << "=== SECTION 1: PINS AND SOURCE-EXTRACTED FACTS ===\n";
    std::cout << "Y20_CANDIDATE_DSPINE2_SHA256_EXPECTED=32d1685fa78009bb1aa58cce11a5be99acf3ba224972db52615ec23366c75c10\n";
    std::cout << "Y20_BASE_V_DSPINE2_SHA256_EXPECTED=6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab\n";
    std::cout << "CONSTANTS kDspine2Block=" << f.kDspine2Block
              << " kDspine2Rows=" << f.kDspine2Rows
              << " kDspine2TopM=" << f.kDspine2TopM
              << " kDspine2Pass1TopK=" << f.kDspine2Pass1TopK
              << " kDspine2Slots=" << f.kDspine2Slots
              << " kDspine2MaxP1=" << f.kDspine2MaxP1
              << " kDspine2HybridMaxRows=" << f.kDspine2HybridMaxRows << "\n";
    std::cout << "CONSTANTS kMaxDraftBlock=" << f.kMaxDraftBlock
              << " kSpecBatchRows=" << f.kSpecBatchRows
              << " kSpecMaxDrafts=" << f.kSpecMaxDrafts
              << " kSpecMaxRows=" << f.kSpecMaxRows
              << " kSpecSlots=" << f.kSpecSlots
              << " kVocab=" << f.kVocab
              << " kMtpBlock=" << f.kMtpBlock
              << " kDflyRows=" << f.kDflyRows << "\n";
    std::cout << "PREDICATES fast_kout_floor=" << f.kout_fast_floor
              << " fast_rank_mult=" << f.fast_rank_mult
              << " probe_k=" << f.probe_k
              << " suffix_multi_cap=" << f.suffix_multi_cap
              << " ema_low_thresh=" << f.ema_low_thresh
              << " ema_low_k=" << f.ema_low_k
              << " ema_mid_thresh=" << f.ema_mid_thresh
              << " ema_mid_k=" << f.ema_mid_k
              << " ema_min_k=" << f.ema_min_k
              << " ema_mult=" << f.ema_mult
              << " backoff_rejects=" << f.kDraftBackoffRejects
              << " probe_steps=" << f.kDraftProbeSteps
              << " backoff_ema=" << f.kDraftBackoffEma << "\n";
    std::cout << "DEFAULTS suffix_limit=" << f.suffix_limit
              << " suffix_min=" << f.suffix_min
              << " dspine2_k=" << f.dspine2_k
              << " dspine2_min_cum_prob=" << f.dspine2_min_cum_prob
              << " dspine2_batch_save=" << int(f.dspine2_batch_save)
              << " spec_max_active=" << f.spec_max_active
              << " spec_multi_k=" << f.spec_multi_k
              << " adaptive=" << int(f.adaptive)
              << " hip_graphs=" << int(f.hip_graphs)
              << " cp_graph=" << int(f.cp_graph)
              << " rdma_zero_copy=" << int(f.rdma_zero_copy) << "\n";
    std::cout << "H_DEFAULTS spec_enabled=" << int(f.h_spec_default)
              << " mixed_batch=" << int(f.h_mixed_default)
              << " suffix_max_k=" << f.h_suffix_default
              << " max_suffix_k=" << f.h_suffix_max
              << " max_batch_seqs=" << f.h_max_batch
              << " temperature_default=" << f.h_temp_default
              << " temperature_range=[0," << f.h_tempmax << "]"
              << " top_p_default=" << f.h_topp_default
              << " top_k_default=" << f.h_topk_default
              << " top_k_max=" << f.h_topk_max << "\n";
    std::cout << "ENV_RANGES";
    for (const auto &[name, range] : f.env_ranges)
        std::cout << " " << name << "=[" << range.first << "," << range.second << "]";
    std::cout << "\n";
    std::cout << "SOURCE_CITATIONS";
    for (const auto &[k, ln] : f.cites) std::cout << " " << k << "=" << ln;
    std::cout << "\n";
    std::cout << "ECO_SPEC_H_DEPTH_CHECK: eco_spec_select defined in H/src/speculation.rs; "
                 "no call in ffi/http/scheduler/main -> not wired to live backend\n";
    std::cout << "GRAPH_CONTROLS_IN_DSPINE2_CPP: none (verified no hip_graphs/cp_graph/multirun_ffn tokens)\n";
}

void print_domain(const Facts &f) {
    std::cout << "\n=== SECTION 2: PRODUCTION MERGE CALL DOMAIN (bs=1..kDspine2Slots) ===\n";
    std::cout << "kind,bs,rows,k_per_rank,k_out,ordered,fast_width_eligible,path,"
                 "d2h_per_rank_bytes,gather_per_rank_bytes,gather_buf_3x_bytes,"
                 "wire_unique_fabric_bytes,wire_tx_per_rank_bytes,wire_rx_per_rank_bytes,"
                 "host_copy_bytes,out_bytes\n";
    for (uint64_t bs = 1; bs <= f.kDspine2Slots; ++bs) {
        BatchBytes b = batch_bytes(f, bs);
        for (int ordered = 0; ordered < 2; ++ordered) {
            MergeShape m = ordered
                ? MergeShape{bs * (f.kDspine2Block - 1), f.kDspine2TopM, f.kDspine2TopM, true}
                : MergeShape{bs * f.kDspine2Rows, f.kDspine2Pass1TopK, f.kDspine2Pass1TopK, false};
            MergeEval ev = eval_merge(f, m, InputClass::NormalFinite);
            uint64_t per_rank = ordered ? b.per_rank_ordered : b.per_rank_unordered;
            std::cout << (ordered ? "ordered_spine" : "unordered_pass1") << "," << bs << ","
                      << m.rows << "," << m.k_per_rank << "," << m.k_out << ","
                      << (ordered ? 1 : 0) << "," << (fast_eligible(f, m) ? 1 : 0) << ","
                      << ev.path << "," << per_rank << "," << per_rank << "," << (f.rdma_world * per_rank)
                      << "," << (f.rdma_world * f.rdma_links * per_rank) << ","
                      << (f.rdma_links * per_rank) << "," << (f.rdma_links * per_rank) << ","
                      << ((1 + 1 + 1 + f.rdma_links + f.rdma_world) * per_rank) << "," << per_rank << "\n";
        }
    }
    // Max checks
    uint64_t max_p1 = f.kDspine2Slots * f.kDspine2Rows * f.kDspine2Pass1TopK;
    std::cout << "DOMAIN_CHECKS max_pass1_n=" << max_p1 << " kDspine2MaxP1=" << f.kDspine2MaxP1
              << " max_gather_buf_3x=" << (f.rdma_world * f.kDspine2Slots * f.kDspine2Rows *
                                           f.kDspine2Pass1TopK * 8)
              << " HM_RDMA_MAX_PAYLOAD_BYTES=" << f.rdma_max_payload << "\n";
}

void print_planner_scenarios(const Facts &f) {
    std::cout << "\n=== SECTION 3: PLANNER-DERIVED PRODUCTION SCENARIOS ===\n";
    std::cout << "profile,S,depths,temps,top_k,suffix_limit,phase,dspine2_calls,bs_list,"
                 "ordered_merges,unordered_merges,pass1_rows,ordered_rows,gather_per_rank_total,"
                 "gather_buf_total,wire_unique_total,d2h_total,fast_rows,generic_rows,"
                 "fast_to_generic,generic_to_fast,paths,reason\n";

    auto emit = [&](const Config &c0, const std::string &label, std::vector<Session> s,
                    InputClass ic = InputClass::NormalFinite) {
        Config c = c0;
        c.name = label;
        validate_config(f, c);
        std::vector<Session> eff = materialize(f, c, s, s.size());
        ScenarioResult sr = build_calls(f, c, eff, s.size());
        Totals t = compute_totals(f, sr, ic);
        std::cout << c.name << "," << eff.size() << "," << depths_str(eff) << "," << temps_str(eff)
                  << "," << eff[0].top_k << "," << c.suffix_limit << ","
                  << (sr.phase.empty() ? "none" : sr.phase) << "," << t.dspine2_calls << ","
                  << (t.bs_list.empty() ? "-" : t.bs_list) << "," << t.ordered_merges << ","
                  << t.unordered_merges << "," << (t.pass1_rows_list.empty() ? "-" : t.pass1_rows_list)
                  << "," << (t.ordered_rows_list.empty() ? "-" : t.ordered_rows_list) << ","
                  << t.gather_per_rank << "," << t.gather_buf << "," << t.wire_unique << ","
                  << t.d2h << "," << t.fast_rows << "," << t.generic_rows << ","
                  << t.fast_to_generic << "," << t.generic_to_fast << ","
                  << (t.path_summary.empty() ? "-" : t.path_summary) << ","
                  << (sr.reason.empty() ? "ok" : sr.reason) << "\n";
    };

    Config base = default_config(f);
    base.name = "default_spec_on";
    for (uint64_t S : {1ull, 2ull, 4ull, 8ull}) {
        std::vector<Session> s(S);
        for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.remaining = 1024; }
        emit(base, "default_initial_S" + std::to_string(S), s);
    }
    // Solo near max_tokens/remaining: depth 3 attainable with default config.
    {
        std::vector<Session> s(1);
        s[0].depth = -1; s[0].temperature = 0.0; s[0].remaining = 3;
        emit(base, "default_solo_remaining3", s);
    }
    // S=2 ema low -> depth 1; S=2 backoff probe -> depth 1.
    {
        std::vector<Session> s(2);
        for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.ema_accept = 1.5; x.remaining = 1024; }
        emit(base, "default_S2_ema1p5", s);
    }
    {
        std::vector<Session> s(2);
        for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.reject_streak = 3; x.backoff_steps = 3; x.ema_accept = 1.0; x.remaining = 1024; }
        emit(base, "default_S2_backoff_probe", s);
    }
    {
        std::vector<Session> s(2);
        for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.reject_streak = 3; x.backoff_steps = 2; x.ema_accept = 1.0; x.remaining = 1024; }
        emit(base, "default_S2_backoff_no_probe", s);
    }
    // S=2 mixed temperature.
    {
        std::vector<Session> s(2);
        s[0].depth = -1; s[0].temperature = 0.0; s[0].remaining = 1024;
        s[1].depth = -1; s[1].temperature = 0.7; s[1].remaining = 1024;
        emit(base, "default_S2_mixed_temp", s);
    }
    // H spec_enabled=false default.
    {
        Config c = base; c.spec_enabled = false; c.name = "H_spec_enabled_false";
        std::vector<Session> s(4);
        for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.remaining = 1024; }
        emit(c, "H_spec_enabled_false_S4", s);
    }
    // Nonadaptive.
    {
        Config c = base; c.adaptive = false; c.name = "nonadaptive";
        for (uint64_t S : {1ull, 2ull, 4ull, 8ull}) {
            std::vector<Session> s(S);
            for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.remaining = 1024; }
            emit(c, "nonadaptive_S" + std::to_string(S), s);
        }
    }
    // spec_max_active=8, spec_multi_k=3.
    {
        Config c = base; c.spec_max_active = 8; c.spec_multi_k = 3; c.name = "multi3";
        for (uint64_t S : {4ull, 8ull}) {
            std::vector<Session> s(S);
            for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.remaining = 1024; }
            emit(c, "multi3_S" + std::to_string(S), s);
        }
    }
    // spec_multi_k=0.
    {
        Config c = base; c.spec_multi_k = 0; c.name = "multi0";
        for (uint64_t S : {1ull, 2ull, 4ull, 8ull}) {
            std::vector<Session> s(S);
            for (auto &x : s) { x.depth = -1; x.temperature = 0.0; x.remaining = 1024; }
            emit(c, "multi0_S" + std::to_string(S), s);
        }
    }
    // suffix_limit=0 immediate phase (use nonadaptive so depth 3 is legal at S=4).
    {
        Config c = base; c.adaptive = false; c.suffix_limit = 0; c.name = "suffix0_nonadaptive";
        std::vector<Session> s(4);
        int d[4] = {1, 2, 3, 0};
        for (int i = 0; i < 4; ++i) { s[i].depth = d[i]; s[i].temperature = 0.0; }
        emit(c, "suffix0_nonadaptive_S4_unequal", s);
        Config c2 = base; c2.adaptive = false; c2.name = "suffix128_nonadaptive";
        emit(c2, "suffix128_nonadaptive_S4_unequal", s);
    }
    // External seed / suffix_hit exclusion.
    {
        Config c = base; c.adaptive = false; c.name = "seed_subset";
        std::vector<Session> s(4);
        int d[4] = {0, 2, 3, 1};
        for (int i = 0; i < 4; ++i) { s[i].depth = d[i]; s[i].temperature = 0.0; }
        s[0].external_seed = true;
        emit(c, "seed_subset_S4", s);
        std::vector<Session> s2 = s;
        s2[1].suffix_hit = true; s2[1].depth = 0; s2[1].external_seed = false;
        emit(c, "suffix_hit_S4", s2);
    }
    // Drafter modes.
    {
        Config c = base; c.dspine2_loaded = false; c.dfly_loaded = true; c.name = "dfly";
        std::vector<Session> s(4);
        for (auto &x : s) { x.depth = 0; x.temperature = 0.0; }
        emit(c, "dfly_S4", s);
    }
    {
        Config c = base; c.dspine2_loaded = false; c.dfly_loaded = false; c.name = "mtp_only";
        std::vector<Session> s(4);
        for (auto &x : s) { x.depth = 0; x.temperature = 0.0; }
        emit(c, "mtp_only_S4", s);
    }
    // Input class transitions at production shapes.
    {
        Config c = base; c.adaptive = false; c.name = "input_classes";
        std::vector<Session> s(1);
        s[0].depth = 8; s[0].temperature = 0.0;
        emit(c, "input_normal_S1_bs1", s, InputClass::NormalFinite);
        emit(c, "input_subnormal_mid_S1_bs1", s, InputClass::SubnormalMid);
        emit(c, "input_sentinel_padding_S1_bs1", s, InputClass::SentinelPaddingAllRows);
        emit(c, "input_high_id_mid_S1_bs1", s, InputClass::HighIdMid);
        emit(c, "input_nonfinite_mid_S1_bs1", s, InputClass::NonfiniteMid);
        emit(c, "input_alternating_S1_bs1", s, InputClass::Alternating);
        std::vector<Session> s2(2);
        for (auto &x : s2) { x.depth = 2; x.temperature = 0.0; }
        emit(c, "input_normal_S2_bs2", s2, InputClass::NormalFinite);
        emit(c, "input_subnormal_mid_S2_bs2", s2, InputClass::SubnormalMid);
        emit(c, "input_sentinel_padding_S2_bs2", s2, InputClass::SentinelPaddingAllRows);
    }
}

void print_requested_grid(const Facts &f) {
    std::cout << "\n=== SECTION 4: REQUESTED GRID S=1/2/4/8 x DEPTH 0/1/2/3 + UNEQUAL LEVELS ===\n";
    std::cout << "grid,profile,S,depths,temps,top_k,attainable,phase,dspine2_calls,bs_list,"
                 "ordered_merges,unordered_merges,pass1_rows,ordered_rows,gather_per_rank_total,"
                 "gather_buf_total,wire_unique_total,fast_rows,generic_rows,paths\n";
    Config c = default_config(f);
    c.adaptive = false; // source-legal config that makes depths 0..3 attainable at any S
    c.name = "grid_adaptive_off";
    validate_config(f, c);
    std::vector<std::string> temp_modes = {"greedy", "sampled", "mixed"};
    for (uint64_t S : {1ull, 2ull, 4ull, 8ull}) {
        struct Pattern { std::string name; std::vector<int> depths; };
        std::vector<Pattern> pats;
        for (int d = 0; d <= 3; ++d) pats.push_back({"uniform" + std::to_string(d), std::vector<int>(S, d)});
        std::vector<int> asc(S), desc(S);
        for (uint64_t i = 0; i < S; ++i) {
            asc[i] = int(i % 4);
            desc[i] = 3 - int(i % 4);
        }
        pats.push_back({"unequal_asc", asc});
        pats.push_back({"unequal_desc", desc});
        for (const auto &p : pats) {
            for (const auto &tm : temp_modes) {
                std::vector<Session> s(S);
                for (uint64_t i = 0; i < S; ++i) {
                    s[i].depth = p.depths[i];
                    s[i].top_k = 0;
                    if (tm == "greedy") s[i].temperature = 0.0;
                    else if (tm == "sampled") s[i].temperature = 0.7;
                    else s[i].temperature = (i % 2 == 0) ? 0.0 : 0.7;
                }
                ScenarioResult sr = build_calls(f, c, s, S);
                Totals t = compute_totals(f, sr, InputClass::NormalFinite);
                std::cout << "grid_" << p.name << "/" << tm << "," << c.name << "," << S << ","
                          << depths_str(s) << "," << temps_str(s) << ",0,1,"
                          << (sr.phase.empty() ? "none" : sr.phase) << "," << t.dspine2_calls << ","
                          << (t.bs_list.empty() ? "-" : t.bs_list) << "," << t.ordered_merges << ","
                          << t.unordered_merges << ","
                          << (t.pass1_rows_list.empty() ? "-" : t.pass1_rows_list) << ","
                          << (t.ordered_rows_list.empty() ? "-" : t.ordered_rows_list) << ","
                          << t.gather_per_rank << "," << t.gather_buf << "," << t.wire_unique << ","
                          << t.fast_rows << "," << t.generic_rows << ","
                          << (t.path_summary.empty() ? "-" : t.path_summary) << "\n";
            }
        }
    }
}

void print_controls_and_negatives(const Facts &f, const std::string &y12dir) {
    std::cout << "\n=== SECTION 5: CONTROLS, INVARIANTS, NEGATIVE CASES ===\n";
    // 5a graph/mode invariance.
    Config base = default_config(f);
    base.adaptive = false;
    std::vector<Session> s(4);
    int d[4] = {1, 2, 3, 0};
    for (int i = 0; i < 4; ++i) { s[i].depth = d[i]; s[i].temperature = 0.7; }
    auto signature = [&](const Config &c) -> std::string {
        ScenarioResult sr = build_calls(f, c, s, s.size());
        Totals t = compute_totals(f, sr, InputClass::NormalFinite);
        std::ostringstream o;
        o << t.dspine2_calls << "|" << t.bs_list << "|" << t.ordered_merges << "|"
          << t.unordered_merges << "|" << t.gather_per_rank << "|" << t.wire_unique << "|"
          << sr.phase;
        return o.str();
    };
    std::string ref = signature(base);
    std::cout << "GRAPH_MODE_INVARIANCE base_signature=" << ref << "\n";
    struct Mut { std::string name; Config c; };
    std::vector<Mut> muts;
    { Config c = base; c.hip_graphs = false; muts.push_back({"hip_graphs=0", c}); }
    { Config c = base; c.cp_graph = true; c.hip_graphs = true; c.rdma_zero_copy = true; muts.push_back({"cp_graph=1", c}); }
    { Config c = base; c.mr_ffn_graphs = 1; muts.push_back({"mr_ffn=1", c}); }
    { Config c = base; c.mr_ffn_graphs = 2; muts.push_back({"mr_ffn=2", c}); }
    { Config c = base; c.dspine2_batch_save = true; muts.push_back({"dspine2_batch_save=1", c}); }
    { Config c = base; c.dspine2_min_cum_prob = 0.0; muts.push_back({"min_cum_prob=0", c}); }
    { Config c = base; c.dspine2_min_cum_prob = 1.0; muts.push_back({"min_cum_prob=1", c}); }
    { Config c = base; c.rdma_zero_copy = false; muts.push_back({"rdma_zero_copy=0", c}); }
    for (const auto &m : muts) {
        validate_config(f, m.c);
        std::string sig = signature(m.c);
        if (sig != ref) throw std::runtime_error("graph/mode control changed merge signature: " + m.name);
        std::cout << "GRAPH_MODE_INVARIANT " << m.name << " signature=" << sig << "\n";
    }
    // 5b temperature/top_k grouping.
    std::cout << "GROUPING_CONTROLS\n";
    struct GMode { std::string name; double temp; uint64_t top_k; };
    for (const auto &gm : std::vector<GMode>{
             {"all_greedy_topk0", 0.0, 0}, {"all_greedy_topk40", 0.0, 40},
             {"all_greedy_topkmax", 0.0, f.h_topk_max}, {"all_sampled_topk0", 0.7, 0},
             {"all_sampled_topk40", 0.7, 40}, {"mixed_topk0", -1.0, 0},
             {"mixed_topk40", -1.0, 40}}) {
        std::vector<Session> g(4);
        for (int i = 0; i < 4; ++i) {
            g[i].depth = 2;
            g[i].top_k = gm.top_k;
            g[i].temperature = gm.temp >= 0.0 ? gm.temp : ((i % 2 == 0) ? 0.0 : 0.7);
        }
        ScenarioResult sr = build_calls(f, base, g, 4);
        Totals t = compute_totals(f, sr, InputClass::NormalFinite);
        std::cout << "GROUPING temp_mode=" << gm.name << " top_k=" << gm.top_k
                  << " calls=" << t.dspine2_calls << " bs=" << t.bs_list
                  << " ordered=" << t.ordered_merges << " unordered=" << t.unordered_merges
                  << " gather_per_rank=" << t.gather_per_rank << "\n";
    }
    // 5c negative controls: every listed illegal shape must throw.
    ShapeValidator sv{f, true};
    int neg_ok = 0, neg_total = 0;
    auto expect_fail = [&](const std::string &name, auto fn) {
        ++neg_total;
        try {
            fn();
            std::cerr << "NEGATIVE_CONTROL_FAILED accepted: " << name << "\n";
            throw std::runtime_error("negative control accepted: " + name);
        } catch (const std::runtime_error &e) {
            std::string msg = e.what();
            if (msg.rfind("negative control accepted", 0) == 0) throw;
            ++neg_ok;
            std::cout << "NEGATIVE_REJECTED " << name << " reason=" << msg << "\n";
        }
    };
    expect_fail("sessions=0", [&] { sv.validate_sessions(base, {}); });
    expect_fail("sessions=257", [&] {
        std::vector<Session> x(257);
        for (auto &q : x) q.depth = 0;
        sv.validate_sessions(base, x);
    });
    expect_fail("depth=-1", [&] { std::vector<Session> x(1); x[0].depth = -1; sv.validate_sessions(base, x); });
    expect_fail("depth=9", [&] { std::vector<Session> x(1); x[0].depth = 9; sv.validate_sessions(base, x); });
    expect_fail("depth3_under_default_S2", [&] {
        Config c = default_config(f); c.adaptive = true; c.spec_max_active = 3; c.spec_multi_k = 2;
        std::vector<Session> x(2); x[0].depth = 3; x[1].depth = 3;
        sv.validate_sessions(c, x);
    });
    expect_fail("k_per_rank=1025", [&] { sv.validate_merge({8, 1025, 1024, false}); });
    expect_fail("k_out=1025", [&] { sv.validate_merge({8, 1024, 1025, false}); });
    expect_fail("k_out=3*k_per_rank", [&] { sv.validate_merge({8, 22, 66, false}); });
    expect_fail("k_per_rank=0", [&] { sv.validate_merge({8, 0, 0, false}); });
    expect_fail("k_out=0", [&] { sv.validate_merge({8, 1024, 0, false}); });
    expect_fail("rows=0", [&] { sv.validate_merge({0, 1024, 1024, false}); });
    expect_fail("unordered_rows=7", [&] { sv.validate_merge({7, 1024, 1024, false}); });
    expect_fail("narrow_k_out=128_rows8", [&] { sv.validate_merge({8, 1024, 128, false}); });
    expect_fail("ordered_k1024_rows8", [&] { sv.validate_merge({8, 1024, 1024, true}); });
    expect_fail("ordered_rows8_k16", [&] { sv.validate_merge({8, 16, 16, true}); });
    expect_fail("cp_graph_without_hip_graphs", [&] {
        Config c = base; c.cp_graph = true; c.hip_graphs = false; validate_config(f, c);
    });
    expect_fail("both_dspine2_and_dfly", [&] {
        Config c = base; c.dspine2_loaded = true; c.dfly_loaded = true; validate_config(f, c);
    });
    expect_fail("spec_multi_k=9", [&] { Config c = base; c.spec_multi_k = 9; validate_config(f, c); });
    expect_fail("dspine2_k=9", [&] { Config c = base; c.dspine2_k = 9; validate_config(f, c); });
    expect_fail("temperature=2.5", [&] { std::vector<Session> x(1); x[0].depth = 0; x[0].temperature = 2.5; sv.validate_sessions(base, x); });
    expect_fail("top_k=129281", [&] { std::vector<Session> x(1); x[0].depth = 0; x[0].top_k = 129281; sv.validate_sessions(base, x); });
    expect_fail("top_p=0", [&] { std::vector<Session> x(1); x[0].depth = 0; x[0].top_p = 0.0; sv.validate_sessions(base, x); });
    expect_fail("suffix_limit=513", [&] { Config c = base; c.suffix_limit = 513; validate_config(f, c); });
    expect_fail("seed_depth_nonzero", [&] { std::vector<Session> x(1); x[0].depth = 2; x[0].external_seed = true; sv.validate_sessions(base, x); });
    std::cout << "NEGATIVE_CONTROLS " << neg_ok << "/" << neg_total << " rejected as required\n";
    if (neg_ok != neg_total) throw std::runtime_error("negative control count mismatch");

    // 5d y12 archived benchmark input check (claims only; not Y20 timing).
    Src y12src = load_src(y12dir + "/source.sha256");
    bool has_base = false, has_cand = false;
    for (const auto &l : y12src.lines) {
        if (l.find("6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab") != std::string::npos)
            has_base = true;
        if (l.find("65f1191abdd14371c9968dffa60487840bcdc4d632afe252aac4ac213ff9e253") != std::string::npos)
            has_cand = true;
    }
    if (!has_base || !has_cand) throw std::runtime_error("y12 source.sha256 pin mismatch");
    Src y12csv = load_src(y12dir + "/summary.csv");
    size_t data_rows = y12csv.lines.empty() ? 0 : y12csv.lines.size() - 1;
    std::set<std::string> files, arms, clocks, strata;
    for (size_t i = 1; i < y12csv.lines.size(); ++i) {
        std::stringstream ss(y12csv.lines[i]);
        std::string cell;
        std::vector<std::string> cols;
        while (std::getline(ss, cell, ',')) cols.push_back(cell);
        if (cols.size() < 10) throw std::runtime_error("bad y12 summary row");
        files.insert(cols[0]);
        arms.insert(cols[6]);
        clocks.insert(cols[5]);
        strata.insert(cols[0] + "|" + cols[1] + "|" + cols[2] + "|" + cols[3] + "|" + cols[4]);
    }
    std::cout << "Y12_ARCHIVE_CHECK rows=" << data_rows << " files=" << files.size()
              << " arms=" << arms.size() << " clocks=" << clocks.size()
              << " strata=" << strata.size()
              << " source_base_matches_V=1 source_candidate_differs_Y20=1\n";
    if (data_rows != 612 || files.size() != 3 || arms.size() != 3 || clocks.size() != 2 || strata.size() != 102)
        throw std::runtime_error("y12 summary geometry mismatch");
}

void print_disposition(const Facts &f) {
    BatchBytes maxb = batch_bytes(f, f.kDspine2Slots);
    std::cout << "\n=== SECTION 6: REACHABILITY DISPOSITION ===\n";
    std::cout << "REACHABLE_UNORDERED_PASS1 k_per_rank=" << f.kDspine2Pass1TopK
              << " k_out=" << f.kDspine2Pass1TopK
              << " rows=" << f.kDspine2Rows << "*bs bs=1.." << f.kDspine2Slots
              << " ordered=false fast_width_eligible=1 normal_path=Y20_fast_all_rows\n";
    std::cout << "REACHABLE_ORDERED_SPINE k_per_rank=" << f.kDspine2TopM
              << " k_out=" << f.kDspine2TopM
              << " rows=" << (f.kDspine2Block - 1) << "*bs bs=1.." << f.kDspine2Slots
              << " ordered=true fast_width_eligible=0 path=generic_all(ordered=true)\n";
    std::cout << "NARROW_SHORTLIST_WIDTHS_UNREACHABLE k_out<" << f.kDspine2Pass1TopK
              << " (k_cand is const kDspine2Pass1TopK; no runtime env changes it)\n";
    std::cout << "DEPTH_EFFECT depth=0 excludes session; depth=1.." << f.kDspine2Block
              << " changes per-slot count only; rows always 8*bs where bs is participating sessions per greedy group\n";
    std::cout << "MAX_CALL_BYTES bs=" << f.kDspine2Slots
              << " gather_per_rank=" << maxb.gather_per_rank
              << " gather_buf_3x=" << maxb.gather_buf_3x
              << " wire_unique=" << maxb.wire_unique
              << " d2h=" << maxb.d2h << " host_copy=" << maxb.host_copy << "\n";
    std::cout << "SCOPE_NOTE host merge timing is P7/A scope; this artifact proves reachability and bytes only; "
                 "reject any ~0.35ms claim requiring narrow k_out, ordered fast path, or rows outside 8*bs/7*bs\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::string y20, v, h, y12, d179;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--y20") y20 = need();
            else if (a == "--v") v = need();
            else if (a == "--h") h = need();
            else if (a == "--y12") y12 = need();
            else if (a == "--d179") d179 = need();
            else throw std::runtime_error("unknown arg " + a);
        }
        if (y20.empty() || v.empty() || h.empty() || y12.empty() || d179.empty())
            throw std::runtime_error("usage: d220 --y20 <candidate> --v <v8/kernels> --h <v8/control-plane> --y12 <dir> --d179 <dir>");
        // d179 is a referenced input; verify its delivered report/plan are readable.
        (void)slurp(d179 + "/REPORT.md");
        (void)slurp(d179 + "/PLAN.md");
        Facts f = extract_facts(y20, v, h);
        print_facts(f);
        print_domain(f);
        print_planner_scenarios(f);
        print_requested_grid(f);
        print_controls_and_negatives(f, y12);
        print_disposition(f);
        std::cout << "\nCHECKS failures=0; RESULT: PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "d220 FAIL: " << e.what() << "\n";
        return 1;
    }
}
