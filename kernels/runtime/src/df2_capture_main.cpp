/* Minimal offline DF2TRC2 capture executable.
 *
 * Captures HaloFlash-2 real conditioning features (+ optional target top-k teacher log-probs)
 * from explicit authorized synthetic token IDs on the existing distributed TP3 runtime, without
 * touching any serving bench harness, corpus, or service endpoint.
 *
 * Modes:
 *   1. --simulate-offline : Pure-CPU end-to-end simulation (no GPU/RDMA/model/shards required)
 *      validating causal capture, speculative rejection exclusion, zero future leakage, and
 *      atomic DF2TRC2 flush for both .features.df2trc2 and .teacher.df2trc2 files.
 *   2. Live distributed rank-0 capture (default when --simulate-offline is not passed):
 *      Connects rank 0 via worker_config.hpp env vars (HALOMESH_RANK=0, HALOMESH_INDEX,
 *      HALOMESH_TEXT, HALOMESH_LINK0/1, HALOMESH_KEY, HALOMESH_DF2TRC2_CAPTURE_ROWS,
 *      HALOMESH_DF2TRC2_TEACHER_K), opens an explicit isolated hm_engine_df2_begin_session,
 *      executes prefill + decode steps on authorized synthetic token IDs, and atomically flushes
 *      the verified DF2TRC2 file via hm_engine_df2_flush_session.
 */

#include "df2_capture.hpp"
#include "halomesh_runtime.h"
#include "runtime_internal.hpp"
#include "worker_config.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

struct CliOpts {
    bool simulate = false;
    bool full_hidden = false;
    uint32_t mode = HM_DF2_MODE_TEACHER;
    uint32_t teacher_k = 64u;
    uint32_t seq_id = 1u;
    uint32_t prompt_len = 8u;
    uint32_t gen_len = 12u;
    uint64_t seed = 20260410ULL;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    std::string token_ids_file;
    std::string out_path;
};

bool parse_u64(const char *s, uint64_t &out) {
    if (!s || !*s) return false;
    const char *end = s + std::strlen(s);
    auto r = std::from_chars(s, end, out);
    return r.ec == std::errc{} && r.ptr == end;
}

bool parse_u32(const char *s, uint32_t &out) {
    uint64_t v = 0;
    if (!parse_u64(s, v) || v > UINT32_MAX) return false;
    out = uint32_t(v);
    return true;
}

bool parse_f32(const char *s, float &out) {
    if (!s || !*s) return false;
    char *end = nullptr;
    out = std::strtof(s, &end);
    return end && *end == '\0' && std::isfinite(out);
}

void print_usage() {
    std::fprintf(
        stderr,
        "usage: halomesh_df2_capture --out <path.{features|teacher}.df2trc2>\n"
        "  [--simulate-offline] [--mode teacher|feature-only] [--teacher-k 32..512]\n"
        "  [--synthetic-seed <u64>] [--prompt-len <1..8192>] [--gen-len <6..4096>]\n"
        "  [--token-ids-file <path>] [--seq-id <u32>] [--full-hidden]\n"
        "  [--temperature <f32>] [--top-p <f32>] [--top-k <u32>]\n");
}

bool load_authorized_token_ids(const std::string &path, std::vector<uint32_t> &out) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        st.st_size > (1 << 20)) {
        ::close(fd);
        return false;
    }
    std::string text(size_t(st.st_size), '\0');
    size_t off = 0;
    while (off < text.size()) {
        ssize_t r = ::read(fd, text.data() + off, text.size() - off);
        if (r <= 0) {
            ::close(fd);
            return false;
        }
        off += size_t(r);
    }
    ::close(fd);

    out.clear();
    const char *p = text.c_str();
    while (*p) {
        while (*p && !(*p >= '0' && *p <= '9')) ++p;
        if (!*p) break;
        const char *start = p;
        while (*p >= '0' && *p <= '9') ++p;
        uint32_t tok = 0;
        auto r = std::from_chars(start, p, tok);
        if (r.ec != std::errc{} || r.ptr != p) return false;
        if (tok < 3u || tok >= uint32_t(hmrt::kVocab) || tok == hmrt::kImageToken ||
            tok == hmrt::kEosId)
            return false;
        out.push_back(tok);
    }
    return !out.empty() && out.size() <= HM_STEP_PREFILL_RING_TOKENS;
}

std::vector<uint32_t> make_synthetic_prompt_tokens(uint64_t seed, uint32_t prompt_len) {
    uint64_t x = seed ^ 0xD1B54A32D192ED03ULL;
    std::vector<uint32_t> out(prompt_len);
    for (uint32_t i = 0; i < prompt_len; ++i) {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        out[i] = uint32_t(3u + (z % 60000u));
    }
    return out;
}

void format_sha256_hex(const uint8_t sha[32], char hex[65]) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[2 * i] = kHex[(sha[i] >> 4) & 0xFu];
        hex[2 * i + 1] = kHex[sha[i] & 0xFu];
    }
    hex[64] = '\0';
}

struct LiveCaptureCtx {
    CliOpts opts;
    std::vector<uint32_t> prompt_tokens;
    hm_df2_flush_out_t flush_out{};
};

LiveCaptureCtx *g_live_ctx = nullptr;

struct StepEmitCtx {
    bool got = false;
    bool eos = false;
    uint32_t token = 0;
};

int on_capture_token(void *ctx, const hm_token_event_t *ev) {
    if (!ctx || !ev) return 1;
    auto *sc = static_cast<StepEmitCtx *>(ctx);
    sc->got = true;
    sc->token = ev->token_id;
    sc->eos = (ev->flags & 2u) != 0;
    return 0;
}

hm_engine_status_t run_live_rank0_capture(hm_engine_t *eng) {
    if (!eng || !g_live_ctx) return HM_ENGINE_E_INVALID;
    const auto &opts = g_live_ctx->opts;
    const auto &ptoks = g_live_ctx->prompt_tokens;

    hm_engine_status_t st = hm_engine_set_text_mode(eng, 1u);
    if (st != HM_ENGINE_OK) return st;

    const bool sampled = opts.temperature > 0.0f;
    hm_df2_session_cfg_t scfg{};
    scfg.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    scfg.seq_id = opts.seq_id;
    scfg.mode = opts.mode;
    scfg.teacher_k = (opts.mode == HM_DF2_MODE_TEACHER) ? opts.teacher_k : 0u;
    scfg.flags = HM_DF2_SESSION_SYNTHETIC | (opts.full_hidden ? HM_DF2_SESSION_FULL_HIDDEN : 0u) |
                 (sampled ? HM_DF2_SESSION_SAMPLED : 0u);
    if (sampled) {
        scfg.sample_temp = opts.temperature;
        scfg.sample_top_p = opts.top_p;
        scfg.sample_top_k = int32_t(opts.top_k);
    }

    st = hm_engine_df2_begin_session(eng, &scfg);
    if (st != HM_ENGINE_OK) return st;

    auto abort_and_return = [&](hm_engine_status_t err_st) {
        (void)hm_engine_df2_abort_session(eng, opts.seq_id);
        return err_st;
    };

    hm_runtime_sample_params_t sp{};
    sp.seq_id = opts.seq_id;
    sp.temperature = opts.temperature;
    sp.top_p = opts.top_p;
    sp.top_k = opts.top_k;
    sp.seed = opts.seed;
    sp.max_tokens = opts.gen_len;
    sp.eos_token_id = hmrt::kEosId;
    sp.flags = 0u; // Speculation disabled for clean target trace capture.
    st = hm_engine_set_seq_sampling(eng, &sp);
    if (st != HM_ENGINE_OK) return abort_and_return(st);

    uint64_t step_id = 0;
    const uint32_t p_len = uint32_t(ptoks.size());
    st = hm_engine_stage_prefill_tokens(eng, 0u, ptoks.data(), p_len);
    if (st != HM_ENGINE_OK) return abort_and_return(st);

    // 1. Prefill authorized synthetic token IDs.
    hm_step_batch_t batch{};
    batch.step_id = ++step_id;
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.flags = 2u; // prefill ring valid
    batch.n_slots = 1u;
    batch.token_ring_slot = 0u;
    batch.token_ring_offset = 0u;
    batch.token_ring_count = p_len;
    batch.slots[0].seq_id = opts.seq_id;
    batch.slots[0].pos = 0u;
    batch.slots[0].token_offset = 0u;
    batch.slots[0].token_count = uint16_t(p_len);
    batch.slots[0].kind = 1u; // prefill
    batch.slots[0].flags = 1u | 2u | 4u; // emit | first_prefill | last_chunk
    batch.slots[0].kv_page_cur = UINT32_MAX;
    for (uint32_t &pg : batch.slots[0].new_pages) pg = UINT32_MAX;
    batch.slots[0].total_prompt_tokens = p_len;

    StepEmitCtx emit{};
    st = hm_engine_step_batch(eng, &batch, on_capture_token, &emit);
    if (st != HM_ENGINE_OK || !emit.got) return abort_and_return(st != HM_ENGINE_OK ? st : HM_ENGINE_E_PROTOCOL);

    // 2. Decode gen_len steps feeding each emitted token ID.
    uint32_t cur_pos = p_len;
    uint32_t next_tok = emit.token;
    for (uint32_t g = 0; g < opts.gen_len; ++g) {
        if (emit.eos && g > 0) break;
        hm_step_batch_t db{};
        db.step_id = ++step_id;
        db.abi_version = HM_ENGINE_ABI_VERSION;
        db.world_size = HM_ENGINE_WORLD_SIZE;
        db.flags = 0u;
        db.n_slots = 1u;
        db.n_inline_tokens = 1u;
        db.inline_tokens[0] = next_tok;
        db.slots[0].seq_id = opts.seq_id;
        db.slots[0].pos = cur_pos++;
        db.slots[0].token_offset = 0u;
        db.slots[0].token_count = 1u;
        db.slots[0].kind = 0u;  // decode
        db.slots[0].flags = 1u; // emit
        db.slots[0].kv_page_cur = UINT32_MAX;
        for (uint32_t &pg : db.slots[0].new_pages) pg = UINT32_MAX;

        emit = StepEmitCtx{};
        st = hm_engine_step_batch(eng, &db, on_capture_token, &emit);
        if (st != HM_ENGINE_OK || !emit.got)
            return abort_and_return(st != HM_ENGINE_OK ? st : HM_ENGINE_E_PROTOCOL);
        next_tok = emit.token;
    }

    // 3. Atomic flush + verification + session close.
    hm_df2_flush_req_t freq{};
    freq.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    freq.seq_id = opts.seq_id;
    freq.out_path = opts.out_path.c_str();
    st = hm_engine_df2_flush_session(eng, &freq, &g_live_ctx->flush_out);
    if (st != HM_ENGINE_OK) return abort_and_return(st);

    // 4. Clean post-session cancel of bound seq_id.
    hm_step_batch_t cb{};
    cb.step_id = ++step_id;
    cb.abi_version = HM_ENGINE_ABI_VERSION;
    cb.world_size = HM_ENGINE_WORLD_SIZE;
    cb.n_slots = 1u;
    cb.slots[0].seq_id = opts.seq_id;
    cb.slots[0].kind = 3u; // cancel
    cb.slots[0].kv_page_cur = UINT32_MAX;
    for (uint32_t &pg : cb.slots[0].new_pages) pg = UINT32_MAX;
    (void)hm_engine_step_batch(eng, &cb, nullptr, nullptr);
    return HM_ENGINE_OK;
}

} // namespace

int main(int argc, char **argv) {
    CliOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "halomesh_df2_capture: missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--simulate-offline") {
            opts.simulate = true;
        } else if (arg == "--full-hidden") {
            opts.full_hidden = true;
        } else if (arg == "--out") {
            const char *v = need("--out");
            if (!v) return 2;
            opts.out_path = v;
        } else if (arg == "--mode") {
            const char *v = need("--mode");
            if (!v) return 2;
            if (std::strcmp(v, "teacher") == 0) opts.mode = HM_DF2_MODE_TEACHER;
            else if (std::strcmp(v, "feature-only") == 0) opts.mode = HM_DF2_MODE_FEATURE_ONLY;
            else {
                std::fprintf(stderr, "halomesh_df2_capture: invalid --mode %s\n", v);
                return 2;
            }
        } else if (arg == "--teacher-k") {
            const char *v = need("--teacher-k");
            if (!v || !parse_u32(v, opts.teacher_k)) return 2;
        } else if (arg == "--synthetic-seed") {
            const char *v = need("--synthetic-seed");
            if (!v || !parse_u64(v, opts.seed)) return 2;
        } else if (arg == "--prompt-len") {
            const char *v = need("--prompt-len");
            if (!v || !parse_u32(v, opts.prompt_len)) return 2;
        } else if (arg == "--gen-len") {
            const char *v = need("--gen-len");
            if (!v || !parse_u32(v, opts.gen_len)) return 2;
        } else if (arg == "--seq-id") {
            const char *v = need("--seq-id");
            if (!v || !parse_u32(v, opts.seq_id)) return 2;
        } else if (arg == "--token-ids-file") {
            const char *v = need("--token-ids-file");
            if (!v) return 2;
            opts.token_ids_file = v;
        } else if (arg == "--temperature") {
            const char *v = need("--temperature");
            if (!v || !parse_f32(v, opts.temperature) || opts.temperature < 0.0f) return 2;
        } else if (arg == "--top-p") {
            const char *v = need("--top-p");
            if (!v || !parse_f32(v, opts.top_p) || !(opts.top_p > 0.0f) || opts.top_p > 1.0f)
                return 2;
        } else if (arg == "--top-k") {
            const char *v = need("--top-k");
            if (!v || !parse_u32(v, opts.top_k)) return 2;
        } else {
            std::fprintf(stderr, "halomesh_df2_capture: unknown argument %s\n", arg.c_str());
            print_usage();
            return 2;
        }
    }

    if (opts.out_path.empty() || !hmrt::df2::valid_trace_filename_for_mode(opts.out_path, opts.mode)) {
        std::fprintf(stderr,
                     "halomesh_df2_capture: --out must end in %s for mode=%s\n",
                     opts.mode == HM_DF2_MODE_TEACHER ? hmrt::df2::kSuffixTeacherEnabled
                                                      : hmrt::df2::kSuffixFeatureOnly,
                     opts.mode == HM_DF2_MODE_TEACHER ? "teacher" : "feature-only");
        return 2;
    }

    std::vector<uint32_t> prompt_tokens;
    if (!opts.token_ids_file.empty()) {
        if (!load_authorized_token_ids(opts.token_ids_file, prompt_tokens)) {
            std::fprintf(stderr, "halomesh_df2_capture: failed loading authorized token IDs from %s\n",
                         opts.token_ids_file.c_str());
            return 2;
        }
        opts.prompt_len = uint32_t(prompt_tokens.size());
    } else {
        if (opts.prompt_len < 1u || opts.prompt_len > HM_STEP_PREFILL_RING_TOKENS) {
            std::fprintf(stderr, "halomesh_df2_capture: invalid --prompt-len\n");
            return 2;
        }
        prompt_tokens = make_synthetic_prompt_tokens(opts.seed, opts.prompt_len);
    }

    if (opts.simulate) {
        hmrt::df2::SimConfig sc{};
        sc.seed = opts.seed;
        sc.seq_id = opts.seq_id;
        sc.mode = opts.mode;
        sc.teacher_k = (opts.mode == HM_DF2_MODE_TEACHER) ? opts.teacher_k : 0u;
        sc.prompt_len = uint32_t(prompt_tokens.size());
        sc.gen_len = opts.gen_len;
        sc.session_flags =
            HM_DF2_SESSION_SYNTHETIC | (opts.full_hidden ? HM_DF2_SESSION_FULL_HIDDEN : 0u);
        sc.prompt_tokens = prompt_tokens;
        sc.out_path = opts.out_path;
        hmrt::df2::SimResult res{};
        std::string err;
        if (!hmrt::df2::simulate_offline_capture(sc, res, &err)) {
            std::fprintf(stderr, "halomesh_df2_capture: simulation failed: %s\n", err.c_str());
            return 1;
        }
        char hex[65];
        format_sha256_hex(res.flush_out.sha256, hex);
        std::printf(
            "{\"mode\":\"%s\",\"simulated\":true,\"out_path\":\"%s\",\"bytes\":%llu,"
            "\"committed_rows\":%u,\"prompt_rows\":%u,\"teacher_k\":%u,"
            "\"zero_future_leakage\":%s,\"spec_rejection_excluded\":%s,\"sha256\":\"%s\"}\n",
            opts.mode == HM_DF2_MODE_TEACHER ? "teacher_enabled" : "feature_only",
            opts.out_path.c_str(), static_cast<unsigned long long>(res.flush_out.bytes_written),
            res.flush_out.committed_rows, res.flush_out.prompt_rows, res.flush_out.teacher_k,
            res.zero_future_leakage_verified ? "true" : "false",
            res.speculative_rejection_excluded ? "true" : "false", hex);
        return 0;
    }

    // Live distributed rank-0 capture: fail closed unless HALOMESH_RANK == 0.
    if (env_u64("HALOMESH_RANK", 99) != 0) {
        std::fprintf(stderr,
                     "halomesh_df2_capture: live capture requires HALOMESH_RANK=0 (workers run "
                     "halomesh_worker with matching HALOMESH_DF2TRC2_CAPTURE_ROWS and "
                     "HALOMESH_DF2TRC2_TEACHER_K)\n");
        return 2;
    }

    LiveCaptureCtx ctx{opts, prompt_tokens, {}};
    g_live_ctx = &ctx;
    int rc = run_configured_rank(run_live_rank0_capture);
    g_live_ctx = nullptr;
    if (rc != 0) return rc;

    char hex[65];
    format_sha256_hex(ctx.flush_out.sha256, hex);
    std::printf(
        "{\"mode\":\"%s\",\"simulated\":false,\"out_path\":\"%s\",\"bytes\":%llu,"
        "\"committed_rows\":%u,\"prompt_rows\":%u,\"teacher_k\":%u,\"sha256\":\"%s\"}\n",
        opts.mode == HM_DF2_MODE_TEACHER ? "teacher_enabled" : "feature_only",
        opts.out_path.c_str(), static_cast<unsigned long long>(ctx.flush_out.bytes_written),
        ctx.flush_out.committed_rows, ctx.flush_out.prompt_rows, ctx.flush_out.teacher_k, hex);
    return 0;
}
