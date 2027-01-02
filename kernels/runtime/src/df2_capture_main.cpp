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
 *      executes prefill + decode steps, and atomically flushes the verified DF2TRC2 file.
 *   3. --real-manifest: isolated offline TP3 sequence capture from a strict real train-only
 *      tokenized manifest with separate external approval digest, owner scope and tokenizer
 *      file binding. Real traces never set HM_DF2_SESSION_SYNTHETIC and require teacher_k >= 64.
 *   4. --real-batch: ordered real train-only batch list processed sequentially in ONE resident
 *      TP3 engine load; one isolated sequence at a time, with cancel + rank-agreed pre/post
 *      boundary reset between sequences and no partial trace publication.
 *   5. --validate-real-input / --validate-real-batch: host-only real input validation.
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
    bool real_capture = false;
    bool real_batch = false;
    bool validate_real_input = false;
    bool validate_real_batch = false;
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
    std::string real_manifest;
    std::string real_batch_path;
    std::string batch_sha256;
    std::string manifest_sha256;
    std::string expected_approval_digest;
    std::string tokenizer_path;
    std::string tokenizer_sha256;
    std::string owner_scope;
    std::string prompt_sha256_hex;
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
        "  [--temperature <f32>] [--top-p <f32>] [--top-k <u32>]\n"
        "real TP3 isolated offline sequence capture (teacher mode, teacher_k >= 64):\n"
        "  --real-manifest <manifest.json> --manifest-sha256 <64hex>\n"
        "  --real-batch <batch.json> --batch-sha256 <64hex> (resident TP3 batch)\n"
        "  --expected-approval-digest <64hex> --owner-scope <64hex>\n"
        "  --tokenizer-path <tokenizer.json> --tokenizer-sha256 <64hex>\n"
        "  [--out <path.teacher.df2trc2>] (single manifest only)\n"
        "  --validate-real-input <manifest.json> (host validation only)\n"
        "  --validate-real-batch <batch.json> (host validation only)\n"
        "  prompt_sha256 = SHA256('HALOMESH-DF2TRC2-PROMPT-V1\\n' || tok_id[32] ||\n"
        "                         u32le(count) || i32le(token_id)...)\n");
}

bool parse_env_u32(const char *name, uint64_t limit, uint64_t &out) {
    const char *s = std::getenv(name);
    if (!s || !*s) return false;
    const char *end = s + std::strlen(s);
    auto r = std::from_chars(s, end, out);
    return r.ec == std::errc{} && r.ptr == end && out <= limit;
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

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
        }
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

struct LiveTask {
    uint32_t seq_ordinal = 1u;
    uint32_t seq_id = 0u;
    std::vector<uint32_t> prompt_tokens;
    std::string out_path;
    std::string prompt_sha256_hex;
};

struct LiveCaptureCtx {
    CliOpts opts;
    std::vector<LiveTask> tasks;
    std::vector<hm_df2_flush_out_t> flush_outs;
    uint64_t next_step_id = 0;
    bool real_capture = false;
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

hm_engine_status_t capture_live_sequence(hm_engine_t *eng, LiveCaptureCtx &ctx, const LiveTask &task,
                                         hm_df2_flush_out_t &flush_out) {
    const auto &opts = ctx.opts;
    if (ctx.real_capture) {
        hm_engine_status_t bst =
            hm_engine_df2_sequence_boundary(eng, task.seq_ordinal, 0u, task.seq_id);
        if (bst != HM_ENGINE_OK) return bst;
    }

    hm_engine_status_t st = hm_engine_set_text_mode(eng, 1u);
    if (st != HM_ENGINE_OK) return st;

    const bool sampled = opts.temperature > 0.0f;
    hm_df2_session_cfg_t scfg{};
    scfg.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    scfg.seq_id = task.seq_id;
    scfg.mode = opts.mode;
    scfg.teacher_k = (opts.mode == HM_DF2_MODE_TEACHER) ? opts.teacher_k : 0u;
    scfg.flags = (opts.full_hidden ? HM_DF2_SESSION_FULL_HIDDEN : 0u) |
                 (sampled ? HM_DF2_SESSION_SAMPLED : 0u);
    if (!ctx.real_capture) scfg.flags |= HM_DF2_SESSION_SYNTHETIC;
    if (ctx.real_capture && (scfg.flags & HM_DF2_SESSION_SYNTHETIC))
        return HM_ENGINE_E_INVALID;
    if (sampled) {
        scfg.sample_temp = opts.temperature;
        scfg.sample_top_p = opts.top_p;
        scfg.sample_top_k = int32_t(opts.top_k);
    }

    st = hm_engine_df2_begin_session(eng, &scfg);
    if (st != HM_ENGINE_OK) return st;
    bool session_active = true;

    auto cancel_sequence = [&]() -> hm_engine_status_t {
        hm_step_batch_t cb{};
        cb.step_id = ++ctx.next_step_id;
        cb.abi_version = HM_ENGINE_ABI_VERSION;
        cb.world_size = HM_ENGINE_WORLD_SIZE;
        cb.n_slots = 1u;
        cb.slots[0].seq_id = task.seq_id;
        cb.slots[0].kind = 3u; // cancel
        cb.slots[0].kv_page_cur = UINT32_MAX;
        for (uint32_t &pg : cb.slots[0].new_pages) pg = UINT32_MAX;
        return hm_engine_step_batch(eng, &cb, nullptr, nullptr);
    };
    auto fail_cleanup = [&](hm_engine_status_t err_st) -> hm_engine_status_t {
        if (session_active) {
            (void)hm_engine_df2_abort_session(eng, task.seq_id);
            session_active = false;
        }
        (void)cancel_sequence();
        return err_st;
    };

    hm_runtime_sample_params_t sp{};
    sp.seq_id = task.seq_id;
    sp.temperature = opts.temperature;
    sp.top_p = opts.top_p;
    sp.top_k = opts.top_k;
    sp.seed = opts.seed;
    sp.max_tokens = opts.gen_len;
    sp.eos_token_id = hmrt::kEosId;
    sp.flags = 0u; // Speculation disabled for clean target trace capture.
    st = hm_engine_set_seq_sampling(eng, &sp);
    if (st != HM_ENGINE_OK) return fail_cleanup(st);

    const uint32_t p_len = uint32_t(task.prompt_tokens.size());
    if (p_len == 0 || p_len > HM_STEP_PREFILL_RING_TOKENS)
        return fail_cleanup(HM_ENGINE_E_INVALID);
    st = hm_engine_stage_prefill_tokens(eng, 0u, task.prompt_tokens.data(), p_len);
    if (st != HM_ENGINE_OK) return fail_cleanup(st);

    // 1. Prefill the approved sequence prompt.
    hm_step_batch_t batch{};
    batch.step_id = ++ctx.next_step_id;
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.flags = 2u; // prefill ring valid
    batch.n_slots = 1u;
    batch.token_ring_slot = 0u;
    batch.token_ring_offset = 0u;
    batch.token_ring_count = p_len;
    batch.slots[0].seq_id = task.seq_id;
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
    if (st != HM_ENGINE_OK || !emit.got)
        return fail_cleanup(st != HM_ENGINE_OK ? st : HM_ENGINE_E_PROTOCOL);

    // 2. Decode gen_len steps feeding each emitted token ID.
    uint32_t cur_pos = p_len;
    uint32_t next_tok = emit.token;
    for (uint32_t g = 0; g < opts.gen_len; ++g) {
        if (emit.eos) break;
        hm_step_batch_t db{};
        db.step_id = ++ctx.next_step_id;
        db.abi_version = HM_ENGINE_ABI_VERSION;
        db.world_size = HM_ENGINE_WORLD_SIZE;
        db.flags = 0u;
        db.n_slots = 1u;
        db.n_inline_tokens = 1u;
        db.inline_tokens[0] = next_tok;
        db.slots[0].seq_id = task.seq_id;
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
            return fail_cleanup(st != HM_ENGINE_OK ? st : HM_ENGINE_E_PROTOCOL);
        next_tok = emit.token;
    }

    // 3. Atomic flush + read-back verification + session close.
    hm_df2_flush_req_t freq{};
    freq.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    freq.seq_id = task.seq_id;
    freq.out_path = task.out_path.c_str();
    st = hm_engine_df2_flush_session(eng, &freq, &flush_out);
    if (st != HM_ENGINE_OK) return fail_cleanup(st);
    session_active = false;

    // 4. Require complete worker/rank reset before another sequence may start.
    // The trace was created by us (refuse_existing=true), so remove it if the
    // batch cannot prove a clean rank-agreed reset: fail closed, no unacked trace.
    st = cancel_sequence();
    if (st != HM_ENGINE_OK) {
        if (ctx.real_capture) (void)::unlink(task.out_path.c_str());
        return st;
    }
    if (ctx.real_capture) {
        st = hm_engine_df2_sequence_boundary(eng, task.seq_ordinal, 1u, task.seq_id);
        if (st != HM_ENGINE_OK) {
            (void)::unlink(task.out_path.c_str());
            return st;
        }
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t run_live_rank0_capture(hm_engine_t *eng) {
    if (!eng || !g_live_ctx) return HM_ENGINE_E_INVALID;
    auto &ctx = *g_live_ctx;
    if (ctx.tasks.empty()) return HM_ENGINE_E_INVALID;
    ctx.flush_outs.assign(ctx.tasks.size(), hm_df2_flush_out_t{});
    for (size_t i = 0; i < ctx.tasks.size(); ++i) {
        hm_engine_status_t st = capture_live_sequence(eng, ctx, ctx.tasks[i], ctx.flush_outs[i]);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
}

} // namespace

int main(int argc, char **argv) {
    CliOpts opts;
    bool saw_real_manifest = false, saw_validate_real = false, saw_manifest_sha = false;
    bool saw_real_batch = false, saw_validate_real_batch = false, saw_batch_sha = false;
    bool saw_approval_digest = false, saw_owner_scope = false;
    bool saw_tokenizer_path = false, saw_tokenizer_sha = false;
    bool saw_out = false, saw_mode = false, saw_teacher_k = false, saw_seq_id = false;
    bool saw_gen_len = false, saw_prompt_len = false, saw_synthetic_seed = false;
    bool saw_token_ids_file = false, saw_simulate = false, saw_full_hidden = false;
    bool saw_temperature = false, saw_top_p = false, saw_top_k = false;
    auto once = [&](bool &seen, const char *flag) -> bool {
        if (seen) {
            std::fprintf(stderr, "halomesh_df2_capture: duplicate option %s\n", flag);
            return false;
        }
        seen = true;
        return true;
    };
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
            if (!once(saw_simulate, "--simulate-offline")) return 2;
            opts.simulate = true;
        } else if (arg == "--full-hidden") {
            if (!once(saw_full_hidden, "--full-hidden")) return 2;
            opts.full_hidden = true;
        } else if (arg == "--real-manifest") {
            if (!once(saw_real_manifest, "--real-manifest")) return 2;
            const char *v = need("--real-manifest");
            if (!v || !*v) return 2;
            opts.real_manifest = v;
            opts.real_capture = true;
        } else if (arg == "--real-batch") {
            if (!once(saw_real_batch, "--real-batch")) return 2;
            const char *v = need("--real-batch");
            if (!v || !*v) return 2;
            opts.real_batch_path = v;
            opts.real_batch = true;
        } else if (arg == "--validate-real-batch") {
            if (!once(saw_validate_real_batch, "--validate-real-batch")) return 2;
            const char *v = need("--validate-real-batch");
            if (!v || !*v) return 2;
            opts.real_batch_path = v;
            opts.validate_real_batch = true;
        } else if (arg == "--batch-sha256") {
            if (!once(saw_batch_sha, "--batch-sha256")) return 2;
            const char *v = need("--batch-sha256");
            if (!v) return 2;
            opts.batch_sha256 = v;
        } else if (arg == "--validate-real-input") {
            if (!once(saw_validate_real, "--validate-real-input")) return 2;
            const char *v = need("--validate-real-input");
            if (!v || !*v) return 2;
            opts.real_manifest = v;
            opts.validate_real_input = true;
        } else if (arg == "--manifest-sha256") {
            if (!once(saw_manifest_sha, "--manifest-sha256")) return 2;
            const char *v = need("--manifest-sha256");
            if (!v) return 2;
            opts.manifest_sha256 = v;
        } else if (arg == "--expected-approval-digest") {
            if (!once(saw_approval_digest, "--expected-approval-digest")) return 2;
            const char *v = need("--expected-approval-digest");
            if (!v) return 2;
            opts.expected_approval_digest = v;
        } else if (arg == "--owner-scope") {
            if (!once(saw_owner_scope, "--owner-scope")) return 2;
            const char *v = need("--owner-scope");
            if (!v) return 2;
            opts.owner_scope = v;
        } else if (arg == "--tokenizer-path") {
            if (!once(saw_tokenizer_path, "--tokenizer-path")) return 2;
            const char *v = need("--tokenizer-path");
            if (!v || !*v) return 2;
            opts.tokenizer_path = v;
        } else if (arg == "--tokenizer-sha256") {
            if (!once(saw_tokenizer_sha, "--tokenizer-sha256")) return 2;
            const char *v = need("--tokenizer-sha256");
            if (!v) return 2;
            opts.tokenizer_sha256 = v;
        } else if (arg == "--out") {
            if (!once(saw_out, "--out")) return 2;
            const char *v = need("--out");
            if (!v) return 2;
            opts.out_path = v;
        } else if (arg == "--mode") {
            if (!once(saw_mode, "--mode")) return 2;
            const char *v = need("--mode");
            if (!v) return 2;
            if (std::strcmp(v, "teacher") == 0) opts.mode = HM_DF2_MODE_TEACHER;
            else if (std::strcmp(v, "feature-only") == 0) opts.mode = HM_DF2_MODE_FEATURE_ONLY;
            else {
                std::fprintf(stderr, "halomesh_df2_capture: invalid --mode %s\n", v);
                return 2;
            }
        } else if (arg == "--teacher-k") {
            if (!once(saw_teacher_k, "--teacher-k")) return 2;
            const char *v = need("--teacher-k");
            if (!v || !parse_u32(v, opts.teacher_k)) return 2;
        } else if (arg == "--synthetic-seed") {
            if (!once(saw_synthetic_seed, "--synthetic-seed")) return 2;
            const char *v = need("--synthetic-seed");
            if (!v || !parse_u64(v, opts.seed)) return 2;
        } else if (arg == "--prompt-len") {
            if (!once(saw_prompt_len, "--prompt-len")) return 2;
            const char *v = need("--prompt-len");
            if (!v || !parse_u32(v, opts.prompt_len)) return 2;
        } else if (arg == "--gen-len") {
            if (!once(saw_gen_len, "--gen-len")) return 2;
            const char *v = need("--gen-len");
            if (!v || !parse_u32(v, opts.gen_len)) return 2;
        } else if (arg == "--seq-id") {
            if (!once(saw_seq_id, "--seq-id")) return 2;
            const char *v = need("--seq-id");
            if (!v || !parse_u32(v, opts.seq_id)) return 2;
        } else if (arg == "--token-ids-file") {
            if (!once(saw_token_ids_file, "--token-ids-file")) return 2;
            const char *v = need("--token-ids-file");
            if (!v) return 2;
            opts.token_ids_file = v;
        } else if (arg == "--temperature") {
            if (!once(saw_temperature, "--temperature")) return 2;
            const char *v = need("--temperature");
            if (!v || !parse_f32(v, opts.temperature) || opts.temperature < 0.0f) return 2;
        } else if (arg == "--top-p") {
            if (!once(saw_top_p, "--top-p")) return 2;
            const char *v = need("--top-p");
            if (!v || !parse_f32(v, opts.top_p) || !(opts.top_p > 0.0f) || opts.top_p > 1.0f)
                return 2;
        } else if (arg == "--top-k") {
            if (!once(saw_top_k, "--top-k")) return 2;
            const char *v = need("--top-k");
            if (!v || !parse_u32(v, opts.top_k)) return 2;
        } else {
            std::fprintf(stderr, "halomesh_df2_capture: unknown argument %s\n", arg.c_str());
            print_usage();
            return 2;
        }
    }

    std::vector<uint32_t> prompt_tokens;
    std::vector<LiveTask> live_tasks;
    const int real_mode_count = int(opts.real_capture) + int(opts.real_batch) +
                                int(opts.validate_real_input) + int(opts.validate_real_batch);
    const bool real_input_mode = real_mode_count > 0;
    if (real_mode_count > 1) {
        std::fprintf(stderr, "halomesh_df2_capture: choose exactly one of --real-manifest, "
                             "--real-batch, --validate-real-input, --validate-real-batch\n");
        return 2;
    }
    if (real_input_mode) {
        if (opts.simulate || saw_simulate) {
            std::fprintf(stderr, "halomesh_df2_capture: real input cannot combine with "
                                 "--simulate-offline\n");
            return 2;
        }
        if (!opts.token_ids_file.empty() || saw_synthetic_seed || saw_prompt_len) {
            std::fprintf(stderr, "halomesh_df2_capture: real input forbids synthetic prompt "
                                 "options (--token-ids-file/--synthetic-seed/--prompt-len)\n");
            return 2;
        }
        if (opts.mode != HM_DF2_MODE_TEACHER || opts.teacher_k < 64u ||
            opts.teacher_k > hmrt::df2::kMaxTeacherK) {
            std::fprintf(stderr, "halomesh_df2_capture: real input requires --mode teacher and "
                                 "--teacher-k in [64, 512]\n");
            return 2;
        }
        if (opts.seq_id == 0u) {
            std::fprintf(stderr, "halomesh_df2_capture: real input requires nonzero --seq-id\n");
            return 2;
        }
        if (opts.expected_approval_digest.empty() || opts.owner_scope.empty() ||
            opts.tokenizer_path.empty() || opts.tokenizer_sha256.empty()) {
            std::fprintf(stderr, "halomesh_df2_capture: real input requires "
                                 "--expected-approval-digest, --owner-scope, --tokenizer-path, "
                                 "--tokenizer-sha256\n");
            return 2;
        }
        const bool batch_path_mode = opts.real_batch || opts.validate_real_batch;
        if (batch_path_mode) {
            if (saw_manifest_sha || !opts.manifest_sha256.empty()) {
                std::fprintf(stderr, "--manifest-sha256 is only valid for --real-manifest\n");
                return 2;
            }
            if (opts.batch_sha256.empty()) {
                std::fprintf(stderr, "real batch requires --batch-sha256\n");
                return 2;
            }
            if (saw_out || !opts.out_path.empty()) {
                std::fprintf(stderr, "real batch uses per-sequence out_path; --out is forbidden\n");
                return 2;
            }
        } else {
            if (saw_batch_sha || !opts.batch_sha256.empty()) {
                std::fprintf(stderr, "--batch-sha256 is only valid for --real-batch\n");
                return 2;
            }
            if (opts.manifest_sha256.empty()) {
                std::fprintf(stderr, "real input requires --manifest-sha256\n");
                return 2;
            }
        }

        if (batch_path_mode) {
            hmrt::df2::RealBatchInput batch;
            std::string err;
            if (!hmrt::df2::validate_real_batch_input(
                    opts.real_batch_path, opts.batch_sha256, opts.expected_approval_digest,
                    opts.owner_scope, opts.tokenizer_path, opts.tokenizer_sha256, opts.seq_id,
                    /*allow_test_fixture=*/false, batch, &err)) {
                std::fprintf(stderr, "halomesh_df2_capture: real batch rejected: %s\n", err.c_str());
                return 2;
            }
            if (opts.validate_real_batch) {
                std::printf(
                    "{\"validated_real_batch\":true,\"source_split\":\"train\","
                    "\"test_fixture\":false,\"owner_scope\":\"%s\",\"approval_digest\":\"%s\","
                    "\"tokenizer_sha256\":\"%s\",\"sequences\":%zu}\n",
                    opts.owner_scope.c_str(), opts.expected_approval_digest.c_str(),
                    opts.tokenizer_sha256.c_str(), batch.items.size());
                return 0;
            }
            if (opts.gen_len < hmrt::df2::kMinTail || opts.gen_len > 4096u) {
                std::fprintf(stderr,
                             "halomesh_df2_capture: real input requires --gen-len in [6, 4096]\n");
                return 2;
            }
            size_t max_prompt = 0;
            for (auto &item : batch.items) {
                if (uint64_t(item.input.prompt_tokens.size()) + opts.gen_len >
                    hmrt::df2::kMaxSeqLen) {
                    std::fprintf(stderr,
                                 "halomesh_df2_capture: real batch sequence exceeds max length\n");
                    return 2;
                }
                max_prompt = std::max(max_prompt, item.input.prompt_tokens.size());
                LiveTask task;
                task.seq_ordinal = item.seq_ordinal;
                task.seq_id = item.seq_id;
                task.prompt_tokens = std::move(item.input.prompt_tokens);
                task.out_path = item.out_path;
                char prompt_hex[65];
                format_sha256_hex(item.input.prompt_sha256.data(), prompt_hex);
                task.prompt_sha256_hex = prompt_hex;
                live_tasks.push_back(std::move(task));
            }
            uint64_t env_rows = 0, env_tk = 0;
            if (!parse_env_u32("HALOMESH_DF2TRC2_CAPTURE_ROWS", hmrt::kMaxRows, env_rows) ||
                env_rows == 0 || env_rows < max_prompt) {
                std::fprintf(stderr, "halomesh_df2_capture: real TP3 batch requires "
                                     "HALOMESH_DF2TRC2_CAPTURE_ROWS in [prompt_tokens, %u]\n",
                             unsigned(hmrt::kMaxRows));
                return 2;
            }
            if (!parse_env_u32("HALOMESH_DF2TRC2_TEACHER_K", hmrt::df2::kMaxTeacherK, env_tk) ||
                env_tk != opts.teacher_k || env_tk < 64u) {
                std::fprintf(stderr, "halomesh_df2_capture: real TP3 batch requires "
                                     "HALOMESH_DF2TRC2_TEACHER_K == --teacher-k (>= 64)\n");
                return 2;
            }
        } else {
            hmrt::df2::RealCaptureInput input;
            std::string err;
            if (!hmrt::df2::validate_real_capture_input(
                    opts.real_manifest, opts.manifest_sha256, opts.expected_approval_digest,
                    opts.owner_scope, opts.tokenizer_path, opts.tokenizer_sha256,
                    /*allow_test_fixture=*/false, input, &err)) {
                std::fprintf(stderr, "halomesh_df2_capture: real input rejected: %s\n", err.c_str());
                return 2;
            }
            char prompt_hex[65];
            format_sha256_hex(input.prompt_sha256.data(), prompt_hex);
            opts.owner_scope = input.owner_scope;
            opts.prompt_sha256_hex = prompt_hex;
            if (opts.validate_real_input) {
                if (!opts.out_path.empty() || saw_out) {
                    std::fprintf(
                        stderr,
                        "halomesh_df2_capture: --validate-real-input does not write --out\n");
                    return 2;
                }
                std::printf(
                    "{\"validated_real_input\":true,\"source_split\":\"train\","
                    "\"test_fixture\":false,\"owner_scope\":\"%s\",\"approval_digest\":\"%s\","
                    "\"tokenizer_sha256\":\"%s\",\"prompt_tokens\":%zu,\"prompt_sha256\":\"%s\"}\n",
                    opts.owner_scope.c_str(), opts.expected_approval_digest.c_str(),
                    opts.tokenizer_sha256.c_str(), input.prompt_tokens.size(), prompt_hex);
                return 0;
            }
            if (opts.gen_len < hmrt::df2::kMinTail || opts.gen_len > 4096u) {
                std::fprintf(stderr,
                             "halomesh_df2_capture: real input requires --gen-len in [6, 4096]\n");
                return 2;
            }
            if (uint64_t(input.prompt_tokens.size()) + opts.gen_len > hmrt::df2::kMaxSeqLen) {
                std::fprintf(stderr, "halomesh_df2_capture: real input sequence exceeds max length\n");
                return 2;
            }
            uint64_t env_rows = 0, env_tk = 0;
            if (!parse_env_u32("HALOMESH_DF2TRC2_CAPTURE_ROWS", hmrt::kMaxRows, env_rows) ||
                env_rows == 0 || env_rows < input.prompt_tokens.size()) {
                std::fprintf(stderr, "halomesh_df2_capture: real TP3 capture requires "
                                     "HALOMESH_DF2TRC2_CAPTURE_ROWS in [prompt_tokens, %u]\n",
                             unsigned(hmrt::kMaxRows));
                return 2;
            }
            if (!parse_env_u32("HALOMESH_DF2TRC2_TEACHER_K", hmrt::df2::kMaxTeacherK, env_tk) ||
                env_tk != opts.teacher_k || env_tk < 64u) {
                std::fprintf(stderr, "halomesh_df2_capture: real TP3 capture requires "
                                     "HALOMESH_DF2TRC2_TEACHER_K == --teacher-k (>= 64)\n");
                return 2;
            }
            opts.prompt_len = uint32_t(input.prompt_tokens.size());
            prompt_tokens = std::move(input.prompt_tokens);
            LiveTask task;
            task.seq_ordinal = 1u;
            task.seq_id = opts.seq_id;
            task.prompt_tokens = prompt_tokens;
            task.out_path = opts.out_path;
            task.prompt_sha256_hex = opts.prompt_sha256_hex;
            live_tasks.push_back(std::move(task));
        }
    }

    if (!opts.validate_real_input && !opts.validate_real_batch && !opts.real_batch &&
        (opts.out_path.empty() ||
         !hmrt::df2::valid_trace_filename_for_mode(opts.out_path, opts.mode))) {
        std::fprintf(stderr,
                     "halomesh_df2_capture: --out must end in %s for mode=%s\n",
                     opts.mode == HM_DF2_MODE_TEACHER ? hmrt::df2::kSuffixTeacherEnabled
                                                      : hmrt::df2::kSuffixFeatureOnly,
                     opts.mode == HM_DF2_MODE_TEACHER ? "teacher" : "feature-only");
        return 2;
    }

    if (!opts.real_capture && !opts.real_batch) {
        if (!opts.token_ids_file.empty()) {
            if (!load_authorized_token_ids(opts.token_ids_file, prompt_tokens)) {
                std::fprintf(stderr,
                             "halomesh_df2_capture: failed loading authorized token IDs from %s\n",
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
    }

    if (opts.simulate) {
        hmrt::df2::SimConfig sc{};
        sc.seed = opts.seed;
        sc.seq_id = opts.seq_id;
        sc.mode = opts.mode;
        sc.teacher_k = (opts.mode == HM_DF2_MODE_TEACHER) ? opts.teacher_k : 0u;
        sc.prompt_len = uint32_t(prompt_tokens.size());
        sc.gen_len = opts.gen_len;
        const bool sampled = opts.temperature > 0.0f;
        sc.session_flags = HM_DF2_SESSION_SYNTHETIC |
                           (opts.full_hidden ? HM_DF2_SESSION_FULL_HIDDEN : 0u) |
                           (sampled ? HM_DF2_SESSION_SAMPLED : 0u);
        if (sampled) {
            sc.sample_temp = opts.temperature;
            sc.sample_top_p = opts.top_p;
            sc.sample_top_k = int32_t(opts.top_k);
        }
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
            json_escape(opts.out_path).c_str(),
            static_cast<unsigned long long>(res.flush_out.bytes_written),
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

    LiveCaptureCtx ctx{};
    ctx.opts = opts;
    ctx.real_capture = opts.real_capture || opts.real_batch;
    if (ctx.real_capture) {
        ctx.tasks = std::move(live_tasks);
    } else {
        LiveTask task;
        task.seq_ordinal = 1u;
        task.seq_id = opts.seq_id;
        task.prompt_tokens = std::move(prompt_tokens);
        task.out_path = opts.out_path;
        ctx.tasks.push_back(std::move(task));
    }
    g_live_ctx = &ctx;
    int rc = run_configured_rank(run_live_rank0_capture);
    g_live_ctx = nullptr;
    if (rc != 0) return rc;
    if (ctx.flush_outs.size() != ctx.tasks.size()) return 1;

    if (ctx.real_capture && opts.real_capture) {
        char hex[65];
        format_sha256_hex(ctx.flush_outs[0].sha256, hex);
        std::printf(
            "{\"mode\":\"teacher_enabled\",\"simulated\":false,"
            "\"capture_mode\":\"tp3_isolated_offline_sequence\","
            "\"source_split\":\"train\",\"test_fixture\":false,\"owner_scope\":\"%s\","
            "\"approval_digest\":\"%s\",\"prompt_sha256\":\"%s\",\"out_path\":\"%s\","
            "\"bytes\":%llu,\"committed_rows\":%u,\"prompt_rows\":%u,\"teacher_k\":%u,"
            "\"sha256\":\"%s\"}\n",
            opts.owner_scope.c_str(), opts.expected_approval_digest.c_str(),
            ctx.tasks[0].prompt_sha256_hex.c_str(), json_escape(opts.out_path).c_str(),
            static_cast<unsigned long long>(ctx.flush_outs[0].bytes_written),
            ctx.flush_outs[0].committed_rows, ctx.flush_outs[0].prompt_rows,
            ctx.flush_outs[0].teacher_k, hex);
        return 0;
    }
    if (ctx.real_capture && opts.real_batch) {
        std::string results = "[";
        for (size_t i = 0; i < ctx.tasks.size(); ++i) {
            if (i) results += ",";
            char hex[65];
            format_sha256_hex(ctx.flush_outs[i].sha256, hex);
            results += "{\"ordinal\":" + std::to_string(ctx.tasks[i].seq_ordinal) +
                       ",\"seq_id\":" + std::to_string(ctx.tasks[i].seq_id) +
                       ",\"out_path\":\"" + json_escape(ctx.tasks[i].out_path) +
                       "\",\"prompt_sha256\":\"" + ctx.tasks[i].prompt_sha256_hex +
                       "\",\"bytes\":" + std::to_string(ctx.flush_outs[i].bytes_written) +
                       ",\"committed_rows\":" +
                       std::to_string(ctx.flush_outs[i].committed_rows) +
                       ",\"prompt_rows\":" + std::to_string(ctx.flush_outs[i].prompt_rows) +
                       ",\"teacher_k\":" + std::to_string(ctx.flush_outs[i].teacher_k) +
                       ",\"sha256\":\"" + hex + "\"}";
        }
        results += "]";
        std::printf(
            "{\"mode\":\"teacher_enabled\",\"simulated\":false,"
            "\"capture_mode\":\"tp3_isolated_offline_batch\",\"source_split\":\"train\","
            "\"test_fixture\":false,\"owner_scope\":\"%s\",\"approval_digest\":\"%s\","
            "\"tokenizer_sha256\":\"%s\",\"sequences\":%zu,\"results\":%s}\n",
            opts.owner_scope.c_str(), opts.expected_approval_digest.c_str(),
            opts.tokenizer_sha256.c_str(), ctx.tasks.size(), results.c_str());
        return 0;
    }
    char hex[65];
    format_sha256_hex(ctx.flush_outs[0].sha256, hex);
    std::printf(
        "{\"mode\":\"%s\",\"simulated\":false,\"out_path\":\"%s\",\"bytes\":%llu,"
        "\"committed_rows\":%u,\"prompt_rows\":%u,\"teacher_k\":%u,\"sha256\":\"%s\"}\n",
        opts.mode == HM_DF2_MODE_TEACHER ? "teacher_enabled" : "feature_only",
        json_escape(opts.out_path).c_str(),
        static_cast<unsigned long long>(ctx.flush_outs[0].bytes_written),
        ctx.flush_outs[0].committed_rows, ctx.flush_outs[0].prompt_rows,
        ctx.flush_outs[0].teacher_k, hex);
    return 0;
}
