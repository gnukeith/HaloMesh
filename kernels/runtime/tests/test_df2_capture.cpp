// Focused host regression tests for the DF2TRC2 capture contract.
//
// This executable compiles kernels/runtime/src/df2_capture.cpp directly with
// HM_ENABLE_DF2_CAPTURE=1. Device/HIP paths are not entered: the device commit
// hook is exercised with rank=1 (worker) and teacher_k=0, where row-mask and
// row-offset validation runs and returns before any device or collective call.
// The stubs below satisfy link-time references that are never executed.

#include "df2_capture.hpp"
#include "runtime_internal.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Test-only real-size fixture emitter and roundtrip entry points. The emitter
// uses production CaptureSession/commit/export/flush logic, but marks every
// trace with HM_DF2_SESSION_SYNTHETIC so the output is explicitly test data and
// is rejected by real training loaders.

using namespace hmrt;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace hmrt {

// Exact BF16 rounding used by math.cpp; linked here so this host-only test
// needs only df2_capture.cpp.
uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Never called on the rank=1, teacher_k=0 device-hook path under test.
hm_engine_status_t linear_bf16_to_f32(Engine &, const uint16_t *, const TensorRef &, uint32_t,
                                      float *, unsigned) {
    return HM_ENGINE_E_HIP;
}
hm_engine_status_t gather_full_logits(Engine &, const float *, uint32_t, uint32_t, float *) {
    return HM_ENGINE_E_RDMA;
}

// Engine teardown references these two symbols; no graph/prefetch object is
// constructed by this host-only test.
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}

} // namespace hmrt

namespace {

struct Step {
    std::vector<uint32_t> tokens;
    std::array<std::vector<uint16_t>, df2::kTaps> taps;
    std::vector<uint16_t> kv;
    std::array<std::vector<uint16_t>, df2::kStages> win;
    std::array<std::vector<int32_t>, df2::kStages> picks;
    std::vector<int32_t> teacher_ids;
    std::vector<float> teacher_logp;
};

uint16_t bf16_value(uint32_t seed) {
    return uint16_t(0x3C00u + (seed % 0x0300u));
}

Step make_step(uint32_t p0, uint32_t count, uint32_t teacher_k = 0,
               const std::vector<int32_t> *teacher_top = nullptr) {
    Step s;
    s.tokens.resize(count);
    for (uint32_t i = 0; i < count; ++i) s.tokens[i] = 100u + p0 + i;
    for (uint32_t t = 0; t < df2::kTaps; ++t) {
        s.taps[t].resize(size_t(count) * kHidden);
        for (uint32_t i = 0; i < count; ++i)
            std::fill_n(s.taps[t].data() + size_t(i) * kHidden, kHidden,
                        bf16_value(t * 100u + p0 + i));
    }
    s.kv.resize(size_t(count) * kKVDim);
    for (uint32_t i = 0; i < count; ++i)
        std::fill_n(s.kv.data() + size_t(i) * kKVDim, kKVDim, bf16_value(500u + p0 + i));
    for (uint32_t st = 0; st < df2::kStages; ++st) {
        s.win[st].resize(size_t(count) * kKVDim);
        s.picks[st].assign(size_t(count) * kIndexTopK, -1);
        for (uint32_t i = 0; i < count; ++i) {
            std::fill_n(s.win[st].data() + size_t(i) * kKVDim, kKVDim,
                        bf16_value(600u + st * 20u + p0 + i));
            const uint32_t abs_pos = p0 + i;
            const uint32_t n_valid = std::min<uint32_t>(abs_pos + 1u, uint32_t(kIndexTopK));
            for (uint32_t k = 0; k < n_valid; ++k)
                s.picks[st][size_t(i) * kIndexTopK + k] = int32_t(k);
        }
    }
    if (teacher_k) {
        s.teacher_ids.resize(size_t(count) * teacher_k);
        s.teacher_logp.resize(size_t(count) * (teacher_k + 1u));
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t top = teacher_top ? (*teacher_top)[p0 + i]
                                            : int32_t(200u + p0 + i);
            int32_t *ids = s.teacher_ids.data() + size_t(i) * teacher_k;
            float *lp = s.teacher_logp.data() + size_t(i) * (teacher_k + 1u);
            ids[0] = top;
            lp[0] = float(std::log(0.5));
            for (uint32_t j = 1; j < teacher_k; ++j) {
                int32_t id = 1000 + int32_t(j);
                if (id == top) id = 5000 + int32_t(j);
                ids[j] = id;
                lp[j] = float(std::log(0.45 / double(teacher_k - 1u)));
            }
            lp[teacher_k] = float(std::log(0.05));
        }
    }
    return s;
}

df2::StepMasks full_masks(uint32_t rows) {
    df2::StepMasks m;
    m.reset(rows);
    m.taps = df2::kTapFullMask;
    m.win = df2::kStageFullMask;
    m.picks = df2::kStageFullMask;
    m.has_kv = true;
    return m;
}

bool commit_step(df2::SeqCapture &cap, Step &s, const df2::StepMasks &masks, uint32_t p0,
                 uint32_t valid_rows, bool prefill, std::string &err,
                 const int32_t *teacher_ids = nullptr, const float *teacher_logp = nullptr) {
    std::array<const uint16_t *, df2::kTaps> taps{};
    std::array<const uint16_t *, df2::kStages> win{};
    std::array<const int32_t *, df2::kStages> picks{};
    for (uint32_t t = 0; t < df2::kTaps; ++t) taps[t] = s.taps[t].data();
    for (uint32_t st = 0; st < df2::kStages; ++st) {
        win[st] = s.win[st].data();
        picks[st] = s.picks[st].data();
    }
    return cap.commit_host_span(masks, p0, valid_rows, prefill, s.tokens.data(), taps,
                                s.kv.data(), win, picks, teacher_ids, teacher_logp, &err);
}

void test_host_step_rows() {
    std::string err;
    {
        // rows == 0 must not act as a wildcard for a non-empty host commit.
        df2::SeqCapture cap;
        Step s = make_step(0, 1);
        CHECK(!commit_step(cap, s, full_masks(0), 0, 1, true, err));
        CHECK(err.find("exceeds staged") != std::string::npos);
        CHECK(cap.committed_rows() == 0 && cap.prompt == 0 && cap.tokens.empty());
    }
    {
        // valid_rows > masks.rows must reject and leave the sequence untouched.
        df2::SeqCapture cap;
        Step s = make_step(0, 2);
        CHECK(!commit_step(cap, s, full_masks(1), 0, 2, true, err));
        CHECK(err.find("exceeds staged") != std::string::npos);
        CHECK(cap.committed_rows() == 0 && cap.prompt == 0 && cap.tokens.empty());
    }
    {
        // valid_rows == masks.rows is the control and still succeeds.
        df2::SeqCapture cap;
        Step s = make_step(0, 2);
        CHECK(commit_step(cap, s, full_masks(2), 0, 2, true, err));
        CHECK(cap.committed_rows() == 2 && cap.prompt == 2);
    }
    {
        // Staged step may contain rejected speculation rows beyond valid_rows.
        df2::SeqCapture cap;
        Step s = make_step(0, 4);
        CHECK(commit_step(cap, s, full_masks(4), 0, 2, true, err));
        CHECK(cap.committed_rows() == 2 && cap.prompt == 2);
    }
    {
        // Valid rows shorter than staged rows is allowed for chunked commit.
        df2::SeqCapture cap;
        Step s = make_step(0, 2);
        CHECK(commit_step(cap, s, full_masks(3), 0, 2, true, err));
        CHECK(cap.committed_rows() == 2 && cap.prompt == 2);
    }
    {
        // Empty commit is still rejected independently of the row mask.
        df2::SeqCapture cap;
        Step s = make_step(0, 1);
        CHECK(!commit_step(cap, s, full_masks(1), 0, 0, true, err));
    }
}

void test_device_step_rows_and_offset() {
    SeqState seq{};
    seq.seq_id = 1;
    std::array<uint32_t, 8> tokens{};
    for (uint32_t i = 0; i < tokens.size(); ++i) tokens[i] = 100u + i;

    Engine e;
    e.cfg.rank = 1; // worker path: no rank-0 session or device copy after row validation
    e.df2_capture_rows = 8;
    e.df2_teacher_k = 0;
    e.df2_tap_staged = reinterpret_cast<uint16_t *>(uintptr_t(0x1000));
    e.df2_kv_staged = reinterpret_cast<uint16_t *>(uintptr_t(0x2000));
    e.df2_win_staged = reinterpret_cast<uint16_t *>(uintptr_t(0x3000));
    e.df2_picks_staged = reinterpret_cast<int32_t *>(uintptr_t(0x4000));

    e.df2_step = full_masks(4);
    CHECK(df2::commit_device_span(e, seq, 0, 1, tokens.data(), 0, true) == HM_ENGINE_OK);
    CHECK(df2::commit_device_span(e, seq, 2, 2, tokens.data(), 2, true) == HM_ENGINE_OK);
    CHECK(df2::commit_device_span(e, seq, 3, 2, tokens.data(), 3, true) == HM_ENGINE_E_CAPACITY);
    CHECK(df2::commit_device_span(e, seq, 4, 1, tokens.data(), 4, true) == HM_ENGINE_E_CAPACITY);
    CHECK(df2::commit_device_span(e, seq, 0, 0, tokens.data(), 0, true) == HM_ENGINE_E_CAPACITY);
    e.df2_step = full_masks(0);
    CHECK(df2::commit_device_span(e, seq, 0, 1, tokens.data(), 0, true) == HM_ENGINE_E_CAPACITY);
    e.df2_step = full_masks(1);
    CHECK(df2::commit_device_span(e, seq, 0, 2, tokens.data(), 0, true) == HM_ENGINE_E_CAPACITY);
    e.df2_step = full_masks(4);
    CHECK(df2::commit_device_span(e, seq, UINT32_MAX, 2, tokens.data(), 0, true) ==
          HM_ENGINE_E_CAPACITY);

    // Row offset must also respect the capture arena row capacity.
    e.df2_step = full_masks(16);
    CHECK(df2::commit_device_span(e, seq, 7, 2, tokens.data(), 7, true) == HM_ENGINE_E_CAPACITY);
    CHECK(df2::commit_device_span(e, seq, 7, 1, tokens.data(), 7, true) == HM_ENGINE_OK);

    // Incomplete staging masks still fail with PROTOCOL before row checks.
    e.df2_step = full_masks(4);
    e.df2_step.taps &= ~1u;
    CHECK(df2::commit_device_span(e, seq, 0, 1, tokens.data(), 0, true) == HM_ENGINE_E_PROTOCOL);

    // Rank 0 must fail closed on bad rows before looking for a session.
    e.cfg.rank = 0;
    e.df2_step = full_masks(1);
    CHECK(df2::commit_device_span(e, seq, 0, 2, tokens.data(), 0, true) == HM_ENGINE_E_CAPACITY);
    e.df2_step = full_masks(2);
    CHECK(df2::commit_device_span(e, seq, 0, 2, tokens.data(), 0, true) == HM_ENGINE_E_PROTOCOL);

    // Disabled capture remains a no-op.
    e.df2_capture_rows = 0;
    CHECK(df2::commit_device_span(e, seq, 0, 1, tokens.data(), 0, true) == HM_ENGINE_OK);
}

hm_df2_session_cfg_t session_cfg(uint32_t seq_id, uint32_t mode, uint32_t tk, uint32_t flags) {
    hm_df2_session_cfg_t cfg{};
    cfg.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    cfg.seq_id = seq_id;
    cfg.mode = mode;
    cfg.teacher_k = tk;
    cfg.flags = flags;
    return cfg;
}

void test_session_metadata_validation() {
    std::string err;
    df2::CaptureSession sess;

    auto bad = [&](hm_df2_session_cfg_t cfg, uint32_t engine_tk) {
        df2::CaptureSession s;
        return !s.begin(cfg, engine_tk, &err);
    };

    hm_df2_session_cfg_t cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 32, HM_DF2_SESSION_SYNTHETIC);
    cfg.abi_version += 1;
    CHECK(bad(cfg, 32));
    cfg = session_cfg(0, HM_DF2_MODE_TEACHER, 32, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 32));
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 32, HM_DF2_SESSION_SYNTHETIC | 0x100u);
    CHECK(bad(cfg, 32));
    cfg = session_cfg(9, HM_DF2_MODE_FEATURE_ONLY, 1, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 0));
    cfg = session_cfg(9, HM_DF2_MODE_FEATURE_ONLY, 0, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 32));
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 31, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 31));
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 513, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 513));
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 64, HM_DF2_SESSION_SYNTHETIC);
    CHECK(bad(cfg, 32));
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 32, 0);
    CHECK(bad(cfg, 32)); // real path requires teacher_k >= 64

    // Sampling metadata must be present iff HM_DF2_SESSION_SAMPLED is set.
    cfg = session_cfg(9, HM_DF2_MODE_TEACHER, 32, HM_DF2_SESSION_SYNTHETIC | HM_DF2_SESSION_SAMPLED);
    CHECK(bad(cfg, 32)); // zero temp
    cfg.sample_temp = 0.7f;
    cfg.sample_top_p = 1.1f;
    CHECK(bad(cfg, 32));
    cfg.sample_top_p = 0.9f;
    cfg.sample_top_k = -1;
    CHECK(bad(cfg, 32));
    cfg.sample_top_k = kVocab + 1;
    CHECK(bad(cfg, 32));
    cfg.sample_top_k = 50;
    cfg.flags = HM_DF2_SESSION_SYNTHETIC;
    CHECK(bad(cfg, 32)); // nonzero sample metadata without SAMPLED

    cfg.flags = HM_DF2_SESSION_SYNTHETIC | HM_DF2_SESSION_SAMPLED;
    CHECK(sess.begin(cfg, 32, &err));
    CHECK(!sess.begin(cfg, 32, &err));
    CHECK(!sess.abort(10, &err));
    CHECK(sess.abort(9, &err));
}

void test_teacher_buffer_requirements() {
    std::string err;
    df2::SeqCapture teacher;
    teacher.configure(1, HM_DF2_MODE_TEACHER, 32, HM_DF2_SESSION_SYNTHETIC, 0.f, 0.f, 0);
    Step ts = make_step(0, 2, 32);
    CHECK(!commit_step(teacher, ts, full_masks(2), 0, 2, true, err));
    CHECK(err.find("teacher") != std::string::npos);
    CHECK(commit_step(teacher, ts, full_masks(2), 0, 2, true, err, ts.teacher_ids.data(),
                      ts.teacher_logp.data()));

    df2::SeqCapture feature;
    feature.configure(2, HM_DF2_MODE_FEATURE_ONLY, 0, HM_DF2_SESSION_SYNTHETIC, 0.f, 0.f, 0);
    Step fs = make_step(0, 2, 0);
    CHECK(!commit_step(feature, fs, full_masks(2), 0, 2, true, err, ts.teacher_ids.data(),
                       ts.teacher_logp.data()));
    CHECK(err.find("feature-only") != std::string::npos);
}

bool default_ids(std::array<uint8_t, 32> &target, std::array<uint8_t, 32> &tokenizer) {
    return df2::parse_hex32(df2::kDefaultTargetIdHex, target) &&
           df2::parse_hex32(df2::kDefaultTokenizerIdHex, tokenizer);
}

void test_teacher_trace_metadata() {
    char tmpl[] = "/tmp/hm_df2_meta_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    CHECK(chmod(dir, 0700) == 0);
    const std::string sampled_path = std::string(dir) + "/sampled.teacher.df2trc2";
    const std::string real_path = std::string(dir) + "/real.teacher.df2trc2";
    std::string err;

    // Synthetic sampled teacher trace preserves every metadata field.
    df2::SimConfig sc{};
    sc.seed = 20260412ULL;
    sc.seq_id = 3;
    sc.mode = HM_DF2_MODE_TEACHER;
    sc.teacher_k = 32;
    sc.prompt_len = 4;
    sc.gen_len = 8;
    sc.session_flags = HM_DF2_SESSION_SYNTHETIC | HM_DF2_SESSION_FULL_HIDDEN |
                       HM_DF2_SESSION_SAMPLED;
    sc.sample_temp = 0.7f;
    sc.sample_top_p = 0.9f;
    sc.sample_top_k = 50;
    sc.out_path = sampled_path;
    df2::SimResult res{};
    CHECK(df2::simulate_offline_capture(sc, res, &err));
    CHECK(res.flush_out.mode == HM_DF2_MODE_TEACHER && res.flush_out.teacher_k == 32);
    CHECK(res.flush_out.committed_rows == 12 && res.flush_out.prompt_rows == 4);

    df2::TraceBuffer tb;
    CHECK(df2::read_trace_verified(sampled_path, tb, /*allow_synthetic=*/true, &err));
    CHECK(tb.flags == (df2::kFlagSynthetic | df2::kFlagFullHidden |
                       df2::kFlagHasSampledMeta | df2::kFlagTeacherEnabled));
    CHECK(tb.teacher_k == 32 && tb.is_teacher_enabled());
    CHECK(std::fabs(tb.sample_temp - 0.7f) < 1e-6f);
    CHECK(std::fabs(tb.sample_top_p - 0.9f) < 1e-6f);
    CHECK(tb.sample_top_k == 50);
    CHECK(tb.teacher_ids.size() == size_t(12) * 32u);
    CHECK(tb.teacher_logp.size() == size_t(12) * 33u);
    std::array<uint8_t, 32> want_target{}, want_tokenizer{};
    CHECK(default_ids(want_target, want_tokenizer));
    CHECK(tb.target_id == want_target && tb.tokenizer_id == want_tokenizer);

    // Header/trace serialization round-trips teacher and sampled metadata.
    std::vector<uint8_t> wire;
    CHECK(df2::serialize_trace(tb, wire, true, &err));
    df2::TraceBuffer parsed;
    CHECK(df2::parse_trace_bytes(wire.data(), wire.size(), parsed, true, &err));
    CHECK(parsed.flags == tb.flags && parsed.teacher_k == 32 &&
          parsed.sample_top_k == 50 && parsed.teacher_ids == tb.teacher_ids &&
          parsed.teacher_logp == tb.teacher_logp);

    // Fail closed on identity, flag, and sampling metadata inconsistencies.
    df2::TraceBuffer bad = tb;
    bad.target_id[0] ^= 1u;
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("target/tokenizer") != std::string::npos);
    bad = tb;
    bad.tokenizer_id[31] ^= 1u;
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("target/tokenizer") != std::string::npos);
    bad = tb;
    bad.flags &= ~(df2::kFlagFeatureOnly | df2::kFlagTeacherEnabled);
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("missing") != std::string::npos);
    bad = tb;
    bad.flags |= df2::kFlagFeatureOnly;
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("conflicting") != std::string::npos);
    bad = tb;
    bad.flags &= ~df2::kFlagTeacherEnabled;
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("feature-only") != std::string::npos);
    bad = tb;
    bad.flags &= ~df2::kFlagHasSampledMeta;
    CHECK(!df2::validate_trace(bad, true, &err));
    CHECK(err.find("sample metadata") != std::string::npos);
    df2::TraceBuffer real_small_tk = tb;
    real_small_tk.flags &= ~df2::kFlagSynthetic;
    CHECK(!df2::validate_trace(real_small_tk, false, &err));
    CHECK(err.find("64") != std::string::npos);

    // Real non-sampled teacher trace requires exact greedy alignment at validation time.
    sc = df2::SimConfig{};
    sc.seed = 20260413ULL;
    sc.seq_id = 4;
    sc.mode = HM_DF2_MODE_TEACHER;
    sc.teacher_k = 64;
    sc.prompt_len = 4;
    sc.gen_len = 8;
    sc.session_flags = 0;
    sc.out_path = real_path;
    res = df2::SimResult{};
    CHECK(df2::simulate_offline_capture(sc, res, &err));
    df2::TraceBuffer real_tb;
    CHECK(df2::read_trace_verified(real_path, real_tb, /*allow_synthetic=*/false, &err));
    CHECK(real_tb.flags == df2::kFlagTeacherEnabled && real_tb.teacher_k == 64);
    CHECK(real_tb.sample_temp == 0.0f && real_tb.sample_top_p == 0.0f &&
          real_tb.sample_top_k == 0);
    CHECK(df2::validate_trace(real_tb, false, &err));

    const uint32_t row = real_tb.prompt - 1u;
    const size_t tk = real_tb.teacher_k;
    df2::TraceBuffer misaligned = real_tb;
    int32_t wrong = 120000;
    while (std::find(misaligned.teacher_ids.begin() + size_t(row) * tk,
                     misaligned.teacher_ids.begin() + size_t(row + 1u) * tk,
                     wrong) != misaligned.teacher_ids.begin() + size_t(row + 1u) * tk) {
        ++wrong;
    }
    misaligned.teacher_ids[size_t(row) * tk] = wrong;
    CHECK(!df2::validate_trace(misaligned, false, &err));
    CHECK(err.find("greedy replay") != std::string::npos);

    df2::TraceBuffer dup = real_tb;
    dup.teacher_ids[size_t(row) * tk + 1u] = dup.teacher_ids[size_t(row) * tk];
    CHECK(!df2::validate_trace(dup, false, &err));
    CHECK(err.find("duplicate") != std::string::npos);

    df2::TraceBuffer unnorm = real_tb;
    unnorm.teacher_logp[size_t(row) * (tk + 1u) + tk] += 0.01f;
    CHECK(!df2::validate_trace(unnorm, false, &err));
    CHECK(err.find("unnormalized") != std::string::npos);

    df2::TraceBuffer bad_size = real_tb;
    bad_size.teacher_logp.pop_back();
    CHECK(!df2::validate_trace(bad_size, false, &err));
    CHECK(err.find("size") != std::string::npos);

    unlink(sampled_path.c_str());
    unlink(real_path.c_str());
    rmdir(dir);
}

std::string sha256_hex(const std::string &data) {
    uint8_t digest[32]{};
    unsigned int len = 0;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    CHECK(ctx != nullptr);
    CHECK(EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1);
    CHECK(EVP_DigestUpdate(ctx, data.data(), data.size()) == 1);
    CHECK(EVP_DigestFinal_ex(ctx, digest, &len) == 1 && len == 32);
    EVP_MD_CTX_free(ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0f]);
    }
    return out;
}

std::string prompt_hash_hex(const std::vector<uint32_t> &tokens,
                            const std::string &tokenizer_sha_hex) {
    std::array<uint8_t, 32> tok_id{};
    CHECK(df2::parse_hex32(tokenizer_sha_hex.c_str(), tok_id));
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    CHECK(ctx != nullptr);
    CHECK(EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1);
    const std::string domain = "HALOMESH-DF2TRC2-PROMPT-V1\n";
    CHECK(EVP_DigestUpdate(ctx, domain.data(), domain.size()) == 1);
    CHECK(EVP_DigestUpdate(ctx, tok_id.data(), tok_id.size()) == 1);
    const uint32_t count = uint32_t(tokens.size());
    uint8_t le[4] = {uint8_t(count), uint8_t(count >> 8), uint8_t(count >> 16),
                     uint8_t(count >> 24)};
    CHECK(EVP_DigestUpdate(ctx, le, sizeof(le)) == 1);
    for (uint32_t t : tokens) {
        uint8_t b[4] = {uint8_t(t), uint8_t(t >> 8), uint8_t(t >> 16), uint8_t(t >> 24)};
        CHECK(EVP_DigestUpdate(ctx, b, sizeof(b)) == 1);
    }
    uint8_t digest[32]{};
    unsigned int len = 0;
    CHECK(EVP_DigestFinal_ex(ctx, digest, &len) == 1 && len == 32);
    EVP_MD_CTX_free(ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0f]);
    }
    return out;
}

std::string bytes_hex(const uint8_t *p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[p[i] >> 4]);
        out.push_back(kHex[p[i] & 0x0f]);
    }
    return out;
}

void write_test_file(const std::string &path, const std::string &content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    CHECK(out.good());
    out.write(content.data(), std::streamsize(content.size()));
    CHECK(out.good());
    out.close();
}

std::string token_list_json(const std::vector<uint32_t> &tokens) {
    std::string out = "[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(tokens[i]);
    }
    out.push_back(']');
    return out;
}

std::string manifest_json(const std::string &schema, bool test_fixture,
                          const std::string &source_split, const std::string &owner_scope,
                          const std::string &target_id, const std::string &tokenizer_sha256,
                          const std::string &approval_digest, const std::string &overlap,
                          const std::vector<uint32_t> &tokens, const std::string &prompt_sha256,
                          const std::string &extra_root = "",
                          const std::string &extra_prompt = "") {
    return "{\"schema\":\"" + schema + "\",\"test_fixture\":" +
           (test_fixture ? "true" : "false") + ",\"source_split\":\"" + source_split +
           "\",\"owner_scope\":\"" + owner_scope + "\",\"target_id\":\"" + target_id +
           "\",\"tokenizer_sha256\":\"" + tokenizer_sha256 + "\",\"approval_digest\":\"" +
           approval_digest + "\",\"heldout_overlap_count\":" + overlap + ",\"prompt\":{" +
           "\"token_ids\":" + token_list_json(tokens) + ",\"prompt_sha256\":\"" +
           prompt_sha256 + "\"" + extra_prompt + "}" + extra_root + "}";
}

void test_real_capture_input_validation() {
    char tmpl[] = "/tmp/hm_df2_real_input_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    CHECK(chmod(dir, 0700) == 0);
    const std::string dir_s(dir);
    const std::string tokenizer_path = dir_s + "/tokenizer.fixture.json";
    const std::string manifest_path = dir_s + "/manifest.json";
    const std::string tokenizer_content = "fabricated-test-tokenizer-never-for-training\n";
    write_test_file(tokenizer_path, tokenizer_content);
    const std::string tok_sha = sha256_hex(tokenizer_content);
    const std::string owner = sha256_hex("test-owner");
    const std::string approval = sha256_hex("external-training-approval");
    const std::vector<uint32_t> tokens = {3, 5, 7, 9, 11, 13};
    const std::string prompt_sha = prompt_hash_hex(tokens, tok_sha);

    uint8_t production_prompt_sha[32]{};
    std::array<uint8_t, 32> tok_id{};
    CHECK(df2::parse_hex32(tok_sha.c_str(), tok_id));
    CHECK(df2::prompt_sha256_v1(tokens.data(), tokens.size(), tok_id, production_prompt_sha));
    CHECK(bytes_hex(production_prompt_sha, 32) == prompt_sha);

    auto write_manifest = [&](const std::string &content) {
        write_test_file(manifest_path, content);
        return sha256_hex(content);
    };
    const std::string base = manifest_json(
        "halomesh-df2trc2-capture-v1", true, "train", owner, df2::kDefaultTargetIdHex, tok_sha,
        approval, "0", tokens, prompt_sha);

    // Fabricated fixture is explicitly marked test_fixture and usable only by the
    // test-only allowance; the real path rejects it.
    std::string msha = write_manifest(base);
    df2::RealCaptureInput input;
    std::string err;
    CHECK(df2::validate_real_capture_input(manifest_path, msha, approval, owner, tokenizer_path,
                                           tok_sha, /*allow_test_fixture=*/true, input, &err));
    CHECK(input.test_fixture && input.owner_scope == owner &&
          input.approval_digest == approval && input.tokenizer_sha256 == tok_sha &&
          input.prompt_tokens == tokens &&
          bytes_hex(input.prompt_sha256.data(), 32) == prompt_sha);
    CHECK(!df2::validate_real_capture_input(manifest_path, msha, approval, owner, tokenizer_path,
                                            tok_sha, /*allow_test_fixture=*/false, input, &err));
    CHECK(err.find("test fixture") != std::string::npos);

    // A real (test_fixture=false) manifest still must bind to the pinned tokenizer digest.
    const std::string real_unpinned = manifest_json(
        "halomesh-df2trc2-capture-v1", false, "train", owner, df2::kDefaultTargetIdHex, tok_sha,
        approval, "0", tokens, prompt_sha);
    msha = write_manifest(real_unpinned);
    CHECK(!df2::validate_real_capture_input(manifest_path, msha, approval, owner, tokenizer_path,
                                            tok_sha, true, input, &err));
    CHECK(err.find("pinned tokenizer") != std::string::npos);

    // Real pinned manifest with a mismatched tokenizer file is rejected on the host.
    const std::string pinned_prompt_sha =
        prompt_hash_hex(tokens, df2::kDefaultTokenizerIdHex);
    const std::string real_pinned = manifest_json(
        "halomesh-df2trc2-capture-v1", false, "train", owner, df2::kDefaultTargetIdHex,
        df2::kDefaultTokenizerIdHex, approval, "0", tokens, pinned_prompt_sha);
    msha = write_manifest(real_pinned);
    CHECK(!df2::validate_real_capture_input(manifest_path, msha, approval, owner, tokenizer_path,
                                            df2::kDefaultTokenizerIdHex, false, input, &err));
    CHECK(err.find("tokenizer file digest") != std::string::npos);

    // Every metadata rejection path, using the test fixture allowance only for the
    // non-identity portions that are easier to exercise with fabricated files.
    auto reject_with = [&](const std::string &content, const std::string &exp_msha,
                           const std::string &exp_approval, const std::string &tok_path,
                           const std::string &exp_tok, const char *needle) {
        const std::string sha = write_manifest(content);
        const std::string &use_msha = exp_msha.empty() ? sha : exp_msha;
        CHECK(!df2::validate_real_capture_input(manifest_path, use_msha, exp_approval, owner,
                                                tok_path, exp_tok, true, input, &err));
        if (needle && *needle) {
            if (err.find(needle) == std::string::npos)
                std::fprintf(stderr, "expected error containing '%s', got '%s'\n", needle,
                             err.c_str());
            CHECK(err.find(needle) != std::string::npos);
        }
    };
    for (const char *bad_split : {"val", "validation", "heldout", "held-out", "test", "sealed",
                                  "TRAIN"}) {
        reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, bad_split, owner,
                                  df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens,
                                  prompt_sha),
                    "", approval, tokenizer_path, tok_sha, "train-only");
    }
    reject_with(base, std::string(64, '0'), approval, tokenizer_path, tok_sha, "manifest");
    CHECK(!df2::validate_real_capture_input(manifest_path, write_manifest(base), approval,
                                            sha256_hex("other-owner"), tokenizer_path, tok_sha,
                                            true, input, &err));
    CHECK(err.find("owner_scope mismatch") != std::string::npos);
    reject_with(base, "", sha256_hex("other-approval"), tokenizer_path, tok_sha, "approval digest");
    reject_with(base, "", std::string(63, 'a'), tokenizer_path, tok_sha, "approval digest");
    reject_with(manifest_json("wrong-schema", true, "train", owner, df2::kDefaultTargetIdHex,
                              tok_sha, approval, "0", tokens, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "schema");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", std::string(64, 'A'),
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "owner_scope");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", std::string(64, '0'),
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "owner_scope");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              std::string(64, 'b'), tok_sha, approval, "0", tokens, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "target_id");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "1", tokens,
                              prompt_sha),
                "", approval, tokenizer_path, tok_sha, "overlap");
    reject_with(base, "", approval, tokenizer_path, sha256_hex("other-tokenizer"), "tokenizer");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens,
                              std::string(64, 'c')),
                "", approval, tokenizer_path, tok_sha, "prompt sha256");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0",
                              std::vector<uint32_t>{3, 1}, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "disallowed");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0",
                              std::vector<uint32_t>{3, 129264}, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "disallowed");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0",
                              std::vector<uint32_t>{3, 129280}, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "out of range");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", {}, prompt_sha),
                "", approval, tokenizer_path, tok_sha, "length");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens, prompt_sha,
                              ",\"heldout\":[\"secret\"]"),
                "", approval, tokenizer_path, tok_sha, "unexpected");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0", tokens, prompt_sha,
                              "", ",\"extra\":true"),
                "", approval, tokenizer_path, tok_sha, "unexpected");
    reject_with("{\"schema\":\"halomesh-df2trc2-capture-v1\",\"schema\":\"halomesh-df2trc2-capture-v1\","
                "\"test_fixture\":true,\"source_split\":\"train\",\"owner_scope\":\"" + owner +
                "\",\"target_id\":\"" + std::string(df2::kDefaultTargetIdHex) +
                "\",\"tokenizer_sha256\":\"" + tok_sha + "\",\"approval_digest\":\"" + approval +
                "\",\"heldout_overlap_count\":0,\"prompt\":{\"token_ids\":" +
                token_list_json(tokens) + ",\"prompt_sha256\":\"" + prompt_sha + "\"}}",
                "", approval, tokenizer_path, tok_sha, "duplicate");
    reject_with(base + " trailing", "", approval, tokenizer_path, tok_sha, "trailing");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "0.0", tokens,
                              prompt_sha),
                "", approval, tokenizer_path, tok_sha, "integer");
    reject_with(manifest_json("halomesh-df2trc2-capture-v1", true, "train", owner,
                              df2::kDefaultTargetIdHex, tok_sha, approval, "-0", tokens,
                              prompt_sha),
                "", approval, tokenizer_path, tok_sha, "ambiguous");

    // Symlink inputs are refused for both manifest and tokenizer binding.
    const std::string link_tok = dir_s + "/tokenizer.link";
    const std::string link_manifest = dir_s + "/manifest.link";
    CHECK(symlink(tokenizer_path.c_str(), link_tok.c_str()) == 0);
    CHECK(symlink(manifest_path.c_str(), link_manifest.c_str()) == 0);
    msha = write_manifest(base);
    CHECK(!df2::validate_real_capture_input(link_manifest, msha, approval, owner, tokenizer_path,
                                            tok_sha, true, input, &err));
    CHECK(err.find("symlink") != std::string::npos);
    CHECK(!df2::validate_real_capture_input(manifest_path, msha, approval, owner, link_tok, tok_sha,
                                            true, input, &err));
    CHECK(err.find("symlink") != std::string::npos);

    // Serving head chunk policy used by teacher extraction.
    HeadChunk c = head_chunk(0, 1, 100);
    CHECK(c.first == 0 && c.count == 1);
    c = head_chunk(0, 100, 100);
    CHECK(c.first == 0 && c.count == 100);
    c = head_chunk(0, 300, 43104);
    CHECK(c.first == 0 && c.count == 150);
    c = head_chunk(150, 300, 43104);
    CHECK(c.first == 150 && c.count == 150);
    c = head_chunk(0, 500, 43104);
    CHECK(c.first == 0 && c.count == 250);
    c = head_chunk(250, 500, 43104);
    CHECK(c.first == 250 && c.count == 250);
    c = head_chunk(500, 600, 43104);
    CHECK(c.first == 400 && c.count == 200);

    unlink(link_tok.c_str());
    unlink(link_manifest.c_str());
    unlink(manifest_path.c_str());
    unlink(tokenizer_path.c_str());
    rmdir(dir);
}

std::string batch_item_json(const std::string &manifest_path, const std::string &manifest_sha,
                            const std::string &out_path) {
    return "{\"manifest_path\":\"" + manifest_path + "\",\"manifest_sha256\":\"" +
           manifest_sha + "\",\"out_path\":\"" + out_path + "\"}";
}

std::string batch_json(bool test_fixture, const std::vector<std::string> &items,
                       const std::string &extra_root = "") {
    std::string out = "{\"schema\":\"halomesh-df2trc2-real-batch-v1\",\"test_fixture\":" +
                      std::string(test_fixture ? "true" : "false") + ",\"sequences\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        out += items[i];
    }
    out += "]" + extra_root + "}";
    return out;
}

void test_real_batch_validation_and_boundaries() {
    char tmpl[] = "/tmp/hm_df2_real_batch_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    CHECK(chmod(dir, 0700) == 0);
    const std::string dir_s(dir);
    const std::string tokenizer_path = dir_s + "/tokenizer.fixture.json";
    const std::string batch_path = dir_s + "/batch.json";
    const std::string m1_path = dir_s + "/m1.json";
    const std::string m2_path = dir_s + "/m2.json";
    const std::string m3_path = dir_s + "/m3.json";
    const std::string out1 = dir_s + "/s1.teacher.df2trc2";
    const std::string out2 = dir_s + "/s2.teacher.df2trc2";
    const std::string out3 = dir_s + "/s3.features.df2trc2";
    const std::string tok_content = "fabricated-batch-test-tokenizer-never-for-training\n";
    write_test_file(tokenizer_path, tok_content);
    const std::string tok_sha = sha256_hex(tok_content);
    const std::string owner = sha256_hex("batch-test-owner");
    const std::string approval = sha256_hex("batch-external-approval");
    const std::vector<uint32_t> toks1 = {3, 5, 7, 9, 11, 13};
    const std::vector<uint32_t> toks2 = {3, 5, 7, 9, 11, 17};
    const std::string psha1 = prompt_hash_hex(toks1, tok_sha);
    const std::string psha2 = prompt_hash_hex(toks2, tok_sha);
    auto mjson = [&](const std::vector<uint32_t> &toks, const std::string &psha,
                     const std::string &split = "train", bool test_fixture = true) {
        return manifest_json("halomesh-df2trc2-capture-v1", test_fixture, split, owner,
                             df2::kDefaultTargetIdHex, tok_sha, approval, "0", toks, psha);
    };
    const std::string m1 = mjson(toks1, psha1);
    const std::string m2 = mjson(toks2, psha2);
    write_test_file(m1_path, m1);
    write_test_file(m2_path, m2);
    const std::string m1_sha = sha256_hex(m1);
    const std::string m2_sha = sha256_hex(m2);
    auto write_batch = [&](const std::string &content) {
        write_test_file(batch_path, content);
        return sha256_hex(content);
    };
    const std::string batch_base =
        batch_json(true, {batch_item_json(m1_path, m1_sha, out1),
                          batch_item_json(m2_path, m2_sha, out2)});
    std::string bsha = write_batch(batch_base);
    df2::RealBatchInput batch;
    std::string err;
    CHECK(df2::validate_real_batch_input(batch_path, bsha, approval, owner, tokenizer_path,
                                         tok_sha, 10u, /*allow_test_fixture=*/true, batch, &err));
    CHECK(batch.test_fixture && batch.owner_scope == owner &&
          batch.approval_digest == approval && batch.tokenizer_sha256 == tok_sha &&
          batch.items.size() == 2);
    CHECK(batch.items[0].seq_ordinal == 1 && batch.items[0].seq_id == 10 &&
          batch.items[0].out_path == out1 && batch.items[0].input.prompt_tokens == toks1);
    CHECK(batch.items[1].seq_ordinal == 2 && batch.items[1].seq_id == 11 &&
          batch.items[1].out_path == out2 && batch.items[1].input.prompt_tokens == toks2);
    CHECK(!df2::validate_real_batch_input(batch_path, bsha, approval, owner, tokenizer_path,
                                          tok_sha, 10u, /*allow_test_fixture=*/false, batch, &err));
    CHECK(err.find("test fixture") != std::string::npos);
    CHECK(!df2::validate_real_batch_input(batch_path, bsha, approval, owner, tokenizer_path,
                                          tok_sha, 0u, true, batch, &err));
    CHECK(err.find("base seq_id") != std::string::npos);
    CHECK(!df2::validate_real_batch_input(batch_path, std::string(64, '0'), approval, owner,
                                          tokenizer_path, tok_sha, 10u, true, batch, &err));
    CHECK(err.find("batch digest") != std::string::npos);
    CHECK(!df2::validate_real_batch_input(batch_path, bsha, sha256_hex("wrong-approval"), owner,
                                          tokenizer_path, tok_sha, 10u, true, batch, &err));
    CHECK(err.find("approval digest") != std::string::npos);

    auto reject_batch = [&](const std::string &content, uint32_t base, const char *needle) {
        const std::string sha = write_batch(content);
        CHECK(!df2::validate_real_batch_input(batch_path, sha, approval, owner, tokenizer_path,
                                              tok_sha, base, true, batch, &err));
        if (needle && *needle) {
            if (err.find(needle) == std::string::npos)
                std::fprintf(stderr, "expected batch error containing '%s', got '%s'\n", needle,
                             err.c_str());
            CHECK(err.find(needle) != std::string::npos);
        }
    };
    reject_batch(batch_json(false, {batch_item_json(m1_path, m1_sha, out1)}), 10u,
                 "test_fixture metadata mismatch");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1),
                                   batch_item_json(m1_path, m1_sha, out2)}),
                 10u, "duplicate manifest_path");
    const std::string m1_ws = m1 + "\n";
    const std::string m1_ws_path = dir_s + "/m1_ws.json";
    write_test_file(m1_ws_path, m1_ws);
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1),
                                   batch_item_json(m1_ws_path, sha256_hex(m1_ws), out2)}),
                 10u, "duplicate prompt_sha256");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1),
                                   batch_item_json(m2_path, m2_sha, out1)}),
                 10u, "duplicate out_path");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out3)}), 10u,
                 ".teacher.df2trc2");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, m1_path)}), 10u,
                 "collides");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1)}, ",\"heldout\":[]"),
                 10u, "unexpected");
    reject_batch(batch_json(true, {}), 10u, "length");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1)}, "").substr(0,
                 batch_json(true, {batch_item_json(m1_path, m1_sha, out1)}).size() - 1),
                 10u, "manifest JSON error");
    const std::string bad_m3 = manifest_json("halomesh-df2trc2-capture-v1", true, "heldout", owner,
                                             df2::kDefaultTargetIdHex, tok_sha, approval, "0",
                                             toks1, psha1);
    write_test_file(m3_path, bad_m3);
    reject_batch(batch_json(true, {batch_item_json(m3_path, sha256_hex(bad_m3), out1)}), 10u,
                 "train-only");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha,
                                                   dir_s + "/bad\\u0000.teacher.df2trc2")}),
                 10u, "path");
    const std::string dup_json =
        "{\"schema\":\"halomesh-df2trc2-real-batch-v1\",\"schema\":\"halomesh-df2trc2-real-batch-v1\","
        "\"test_fixture\":true,\"sequences\":[" +
        batch_item_json(m1_path, m1_sha, out1) + "]}";
    reject_batch(dup_json, 10u, "duplicate");
    reject_batch(batch_json(true, {batch_item_json(m1_path, m1_sha, out1),
                                   batch_item_json(m2_path, m2_sha, out2)}),
                 UINT32_MAX, "overflow");

    // Sequence boundary state: strict pre/post ordering, matching seq_id, no overlap.
    df2::SequenceBoundaryState boundary;
    CHECK(!boundary.accept(0u, 0u, 1u, &err));
    CHECK(!boundary.accept(1u, 0u, 0u, &err));
    CHECK(!boundary.accept(2u, 0u, 1u, &err));
    CHECK(boundary.accept(1u, 0u, 10u, &err));
    CHECK(boundary.active_seq_id == 10u && boundary.next_key == 3u);
    CHECK(!boundary.accept(1u, 1u, 11u, &err));
    CHECK(!boundary.accept(1u, 0u, 10u, &err));
    CHECK(boundary.accept(1u, 1u, 10u, &err));
    CHECK(boundary.active_seq_id == 0u && boundary.next_key == 4u);
    CHECK(boundary.accept(2u, 0u, 20u, &err));
    CHECK(boundary.accept(2u, 1u, 20u, &err));
    CHECK(!boundary.accept(2u, 0u, 30u, &err));
    CHECK(!boundary.accept(0x40000000u, 0u, 1u, &err));

    unlink(m3_path.c_str());
    unlink(m2_path.c_str());
    unlink(m1_ws_path.c_str());
    unlink(m1_path.c_str());
    unlink(batch_path.c_str());
    unlink(tokenizer_path.c_str());
    rmdir(dir);
}

void test_teacher_extraction_metadata() {
    std::string err;
    std::vector<float> logits(kVocab, -25.0f);
    logits[30] = 4.0f;
    logits[10] = 4.0f;
    logits[20] = 4.0f;
    for (uint32_t i = 0; i < 40; ++i) logits[500 + i] = 2.0f - 0.05f * float(i);
    std::array<int32_t, 32> ids{};
    std::array<float, 33> lp{};
    CHECK(df2::extract_teacher_topk_row(logits.data(), uint32_t(kVocab), 32, ids.data(), lp.data(),
                                        &err));
    CHECK(ids[0] == 10 && ids[1] == 20 && ids[2] == 30);
    std::vector<int32_t> sorted(ids.begin(), ids.end());
    std::sort(sorted.begin(), sorted.end());
    CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    for (size_t i = 1; i < ids.size(); ++i) CHECK(lp[i] <= lp[i - 1] + 1e-6f);
    double sum = 0.0;
    for (float v : lp) sum += std::exp(double(v));
    CHECK(std::abs(std::log(sum)) < 2e-5);
    logits[77] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!df2::extract_teacher_topk_row(logits.data(), uint32_t(kVocab), 32, ids.data(), lp.data(),
                                         &err));
}

} // namespace

namespace {

struct FixtureSeq {
    std::string file;
    std::string sha256_hex;
    uint32_t prompt = 0;
    std::vector<int32_t> tokens;
};

std::string hex_lower(const uint8_t bytes[32]) {
    static const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 32; ++i) {
        out.push_back(digits[(bytes[i] >> 4) & 0xF]);
        out.push_back(digits[bytes[i] & 0xF]);
    }
    return out;
}

std::vector<int32_t> fixture_tokens(uint32_t prompt, uint32_t n, uint64_t seed) {
    CHECK(1u <= prompt && n >= prompt + df2::kMinTail && n <= df2::kMaxSeqLen);
    std::vector<int32_t> toks(n);
    for (uint32_t i = 0; i + 1u < n; ++i) {
        const uint32_t salt = i < prompt ? 11u : 101u;
        int32_t tok = int32_t(3u + uint32_t((seed * 131u + uint64_t(i) * 37u + salt) % 900u));
        if (tok == int32_t(kImageToken) || tok == int32_t(kEosId)) tok = 3;
        toks[i] = tok;
    }
    toks[n - 1u] = int32_t(kEosId);
    return toks;
}

FixtureSeq emit_real_size_teacher_fixture(const std::string &dir, const std::string &name,
                                          uint32_t prompt, uint32_t n, uint64_t seed,
                                          uint32_t seq_id) {
    const uint32_t tk = 64u;
    const std::string filename = name + ".teacher.df2trc2";
    const std::string path = dir + "/" + filename;

    FixtureSeq fx;
    fx.file = filename;
    fx.prompt = prompt;
    fx.tokens = fixture_tokens(prompt, n, seed);

    Step full;
    full.tokens.assign(fx.tokens.begin(), fx.tokens.end());
    for (uint32_t t = 0; t < df2::kTaps; ++t) {
        full.taps[t].resize(size_t(n) * kHidden);
        for (uint32_t r = 0; r < n; ++r) {
            uint16_t *dst = full.taps[t].data() + size_t(r) * kHidden;
            for (uint32_t c = 0; c < kHidden; ++c) {
                uint16_t bits = uint16_t(
                    0x3C00u + uint32_t((seed + uint64_t(r) * 131u + t * 17u + c * 7u) % 0x0200u));
                if (!df2::bf16_isfinite(bits)) bits = 0x3C00u;
                dst[c] = bits;
            }
        }
    }
    full.kv.resize(size_t(n) * kKVDim);
    for (uint32_t r = 0; r < n; ++r) {
        uint16_t *dst = full.kv.data() + size_t(r) * kKVDim;
        for (uint32_t c = 0; c < kKVDim; ++c)
            dst[c] = uint16_t(0x3C00u + uint32_t((seed + r * 13u + c * 5u) % 0x0200u));
    }
    for (uint32_t st = 0; st < df2::kStages; ++st) {
        full.win[st].resize(size_t(n) * kKVDim);
        full.picks[st].assign(size_t(n) * kIndexTopK, -1);
        for (uint32_t r = 0; r < n; ++r) {
            uint16_t *wdst = full.win[st].data() + size_t(r) * kKVDim;
            for (uint32_t c = 0; c < kKVDim; ++c)
                wdst[c] = uint16_t(0x3C00u + uint32_t((seed + st * 29u + r * 3u + c) % 0x0200u));
            int32_t *pdst = full.picks[st].data() + size_t(r) * kIndexTopK;
            const uint32_t n_valid = std::min<uint32_t>(r + 1u, uint32_t(kIndexTopK));
            for (uint32_t k = 0; k < n_valid; ++k) pdst[k] = int32_t(k);
        }
    }
    full.teacher_ids.resize(size_t(n) * tk);
    full.teacher_logp.resize(size_t(n) * (tk + 1u));
    std::vector<float> logits(kVocab, -30.0f);
    for (uint32_t r = 0; r < n; ++r) {
        const int32_t top = (r + 1u < n) ? fx.tokens[r + 1u] : 777;
        std::fill(logits.begin(), logits.end(), -30.0f);
        logits[size_t(top)] = 6.0f;
        for (uint32_t j = 1; j < tk; ++j) {
            const int32_t id = int32_t(2000u + j * 3u);
            CHECK(id != top && id < int32_t(kVocab));
            logits[size_t(id)] = 3.0f - 0.01f * float(j);
        }
        std::string err;
        CHECK(df2::extract_teacher_topk_row(
            logits.data(), uint32_t(kVocab), tk,
            full.teacher_ids.data() + size_t(r) * tk,
            full.teacher_logp.data() + size_t(r) * (tk + 1u), &err));
        CHECK(full.teacher_ids[size_t(r) * tk] == top);
    }

    df2::CaptureSession sess;
    hm_df2_session_cfg_t cfg =
        session_cfg(seq_id, HM_DF2_MODE_TEACHER, tk, HM_DF2_SESSION_SYNTHETIC);
    std::string err;
    CHECK(sess.begin(cfg, tk, &err));

    auto commit_span = [&](uint32_t p0, uint32_t rows, bool prefill) {
        df2::StepMasks masks = full_masks(rows);
        std::array<const uint16_t *, df2::kTaps> taps{};
        std::array<const uint16_t *, df2::kStages> win{};
        std::array<const int32_t *, df2::kStages> picks{};
        for (uint32_t t = 0; t < df2::kTaps; ++t)
            taps[t] = full.taps[t].data() + size_t(p0) * kHidden;
        for (uint32_t st = 0; st < df2::kStages; ++st) {
            win[st] = full.win[st].data() + size_t(p0) * kKVDim;
            picks[st] = full.picks[st].data() + size_t(p0) * kIndexTopK;
        }
        CHECK(sess.seq.commit_host_span(
            masks, p0, rows, prefill, full.tokens.data() + p0, taps,
            full.kv.data() + size_t(p0) * kKVDim, win, picks,
            full.teacher_ids.data() + size_t(p0) * tk,
            full.teacher_logp.data() + size_t(p0) * (tk + 1u), &err));
    };
    commit_span(0u, prompt, true);
    commit_span(prompt, n - prompt, false);

    hm_df2_flush_req_t freq{};
    freq.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    freq.seq_id = seq_id;
    freq.out_path = path.c_str();
    hm_df2_flush_out_t out{};
    CHECK(sess.flush(freq, &out, &err));
    CHECK(out.teacher_k == tk && out.committed_rows == n && out.prompt_rows == prompt);
    fx.sha256_hex = hex_lower(out.sha256);
    return fx;
}

std::string seq_json(const std::string &name, const FixtureSeq &fx) {
    std::string out = "{\"name\":\"" + name + "\",\"file\":\"" + fx.file +
                      "\",\"sha256\":\"" + fx.sha256_hex + "\",\"prompt\":" +
                      std::to_string(fx.prompt) + ",\"tokens\":[";
    for (size_t i = 0; i < fx.tokens.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(fx.tokens[i]);
    }
    out += "]}";
    return out;
}

void emit_roundtrip_fixtures(const std::string &dir) {
    CHECK(!dir.empty());
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)
        CHECK(false && "unable to create fixture directory");
    FixtureSeq a = emit_real_size_teacher_fixture(dir, "matched_a", 8u, 28u, 1001u, 101u);
    FixtureSeq b = emit_real_size_teacher_fixture(dir, "matched_b", 12u, 30u, 2002u, 202u);
    std::string json = "{\"test_fixture\":true,\"synthetic\":true,\"teacher_k\":64,"
                       "\"vocab_size\":129280,\"hidden_size\":5120,\"kv_shared_dim\":512,"
                       "\"k_window\":128,\"k_index_topk\":512,\"sequences\":[" +
                       seq_json("matched_a", a) + "," + seq_json("matched_b", b) + "]}\n";
    write_test_file(dir + "/fixtures.json", json);
}

int verify_roundtrip_file(const std::string &in_path, const std::string &out_path,
                          bool allow_synthetic) {
    df2::TraceBuffer tb;
    std::string err;
    if (!df2::read_trace_verified(in_path, tb, allow_synthetic, &err)) {
        std::fprintf(stderr, "roundtrip read failed: %s\n", err.c_str());
        return 1;
    }
    if (!df2::write_trace_atomic(out_path, tb, allow_synthetic, &err, /*refuse_existing=*/true)) {
        std::fprintf(stderr, "roundtrip write failed: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 3 && std::string(argv[1]) == "--emit-roundtrip-fixtures") {
        emit_roundtrip_fixtures(argv[2]);
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--roundtrip") {
        return verify_roundtrip_file(argv[2], argv[3], std::string(argv[4]) == "1");
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: test_df2_capture [--emit-roundtrip-fixtures <dir> | "
                             "--roundtrip <in> <out> <allow_synthetic 0|1>]\n");
        return 2;
    }
    test_host_step_rows();
    test_device_step_rows_and_offset();
    test_session_metadata_validation();
    test_teacher_buffer_requirements();
    test_teacher_trace_metadata();
    test_real_capture_input_validation();
    test_real_batch_validation_and_boundaries();
    test_teacher_extraction_metadata();
    std::printf("DF2TRC2 capture host regression tests passed\n");
    return 0;
}
