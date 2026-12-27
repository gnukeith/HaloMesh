#include "bucket_plan.hpp"
#include "halomesh_json.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cmath>
#include <drm/amdxdna_accel.h>
#include <fcntl.h>
#include <unistd.h>

namespace hm::audio::xdna2 {

namespace {

constexpr std::array<uint32_t, kNumBuckets> kBucketDurationsS = {1u, 2u, 4u, 8u, 16u, 35u};

std::array<BucketSpec, kNumBuckets> make_bucket_table() {
    std::array<BucketSpec, kNumBuckets> t{};
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        const uint32_t dur = kBucketDurationsS[i];
        const uint32_t mel_cap = dur * 100u + 1u;
        const uint32_t enc = subsample_enc_frames(mel_cap);
        const uint64_t xkv = uint64_t(enc) * kCrossKvBytesPerEncFrame;
        t[i] = BucketSpec{
            i,
            dur,
            mel_cap,
            enc,
            uint64_t(mel_cap) * kMelBins * 2ull,
            xkv,
            xkv <= kMemTileKvBudgetBytes,
        };
    }
    return t;
}

bool is_safe_relative_path(const std::string &rel) {
    if (rel.empty() || rel.front() == '/') return false;
    size_t pos = 0;
    while (pos <= rel.size()) {
        const size_t slash = rel.find('/', pos);
        const size_t end = (slash == std::string::npos) ? rel.size() : slash;
        const std::string_view part(rel.data() + pos, end - pos);
        if (part.empty() || part == "." || part == "..") return false;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    for (char c : rel) {
        if (c == '\\' || c == '\0') return false;
    }
    return true;
}

bool is_valid_sha256_hex(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

bool verify_artifact(const std::string &aot_dir, const hm::json::Value &obj, AotArtifact &out,
                     std::string &err) {
    try {
        out.rel_path = std::string(obj.at("path").string());
        out.sha256 = std::string(obj.at("sha256").string());
    } catch (const std::exception &e) {
        err = std::string("AOT manifest artifact entry invalid: ") + e.what();
        return false;
    }
    if (!is_safe_relative_path(out.rel_path)) {
        err = "AOT manifest rejected unsafe artifact path: " + out.rel_path;
        return false;
    }
    if (!is_valid_sha256_hex(out.sha256)) {
        err = "AOT manifest invalid SHA-256 hex for " + out.rel_path;
        return false;
    }
    std::string actual_hex;
    const std::string full = aot_dir + "/" + out.rel_path;
    if (!sha256_file_hex(full, actual_hex, err)) return false;
    if (!constant_time_hex_equal(actual_hex, out.sha256)) {
        err = "AOT artifact SHA-256 mismatch for " + out.rel_path + " (expected " + out.sha256 +
              ", got " + actual_hex + ")";
        return false;
    }
    return true;
}

} // namespace

uint32_t subsample_enc_frames(uint32_t mel_frames) {
    if (mel_frames == 0) return 0;
    uint32_t out = mel_frames;
    for (int i = 0; i < 3; ++i) out = (out - 1u) / 2u + 1u;
    return out;
}

const std::array<BucketSpec, kNumBuckets> &bucket_table() {
    static const std::array<BucketSpec, kNumBuckets> kTable = make_bucket_table();
    return kTable;
}

bool select_bucket(uint32_t frames, uint32_t valid_frames, uint32_t expected_dec_tokens,
                   BucketSelection &out, std::string &err) {
    if (frames < kMinMelFrames || frames > kMaxMelFrames) {
        err = "mel frames out of range [2, 3501]: " + std::to_string(frames);
        return false;
    }
    if (valid_frames == 0 || valid_frames >= frames) {
        err = "valid_frames must satisfy 1 <= valid_frames < frames";
        return false;
    }
    const auto &table = bucket_table();
    for (const auto &spec : table) {
        if (frames <= spec.mel_frames_cap) {
            out.bucket = spec;
            out.input_frames = frames;
            out.valid_frames = valid_frames;
            out.valid_enc_frames = subsample_enc_frames(valid_frames);
            out.estimated_self_kv_bytes = uint64_t(expected_dec_tokens) * kSelfKvBytesPerToken;
            out.kv_fits_memtile_l2 =
                (spec.cross_kv_bytes + out.estimated_self_kv_bytes) <= kMemTileKvBudgetBytes;
            return true;
        }
    }
    err = "no AIE2p bucket accommodates " + std::to_string(frames) + " mel frames";
    return false;
}

uint64_t estimate_chunk_bf16_bytes(const BucketSelection &sel, uint32_t verify_passes,
                                   bool use_ctc_head, uint32_t batch_m) {
    const uint32_t bm = std::max(1u, batch_m);
    const uint32_t passes = std::max(1u, verify_passes);
    const uint64_t enc_weights =
        kEncoderAllBf16Bytes + kDecOnceChunkBytes + (use_ctc_head ? kAuxCtcHeadBytes : 0ull);
    const uint64_t enc_acts = uint64_t(bm) * (sel.bucket.mel_bf16_bytes + sel.bucket.cross_kv_bytes);
    const uint64_t total_kv =
        uint64_t(bm) * (sel.bucket.cross_kv_bytes + sel.estimated_self_kv_bytes);
    const uint64_t kv_spill_per_step =
        (total_kv > kMemTileKvBudgetBytes) ? (total_kv - kMemTileKvBudgetBytes) : 0ull;
    // 1 prompt prefill pass + `passes` decode/verify passes sharing decoder weights across `bm`.
    const uint64_t dec_bytes =
        kDecStepActiveBytes + uint64_t(passes) * (kDecStepActiveBytes + kv_spill_per_step);
    return enc_weights + enc_acts + dec_bytes;
}

bool parse_precision_mode(const char *env_val, PrecisionMode &out, std::string &err) {
    if (!env_val || !*env_val) {
        out = PrecisionMode::PureBf16MacElem64;
        return true;
    }
    const std::string_view v(env_val);
    if (v == "bf16" || v == kPureBf16PrecisionId) {
        out = PrecisionMode::PureBf16MacElem64;
        return true;
    }
    err = "unsupported HALOMESH_AUDIO_PRECISION='" + std::string(v) +
          "'; only pure native BF16 (bf16 / bf16_mac_elem_64) is permitted under the lossless "
          "contract";
    return false;
}

DramPacer::DramPacer(PacingPolicy policy) : policy_(policy) {}

void DramPacer::set_policy(const PacingPolicy &policy) {
    policy_ = policy;
    initialized_ = false;
    tokens_bytes_ = 0.0;
}

uint64_t DramPacer::consume_bytes(uint64_t bytes, uint64_t now_ns) {
    total_bytes_ += bytes;
    if (!policy_.gpu_active || policy_.dram_cap_gbs_when_gpu_active <= 0.0) return 0;

    const double rate_bytes_per_ns = policy_.dram_cap_gbs_when_gpu_active; // GB/s == B/ns
    // Cap burst refill to a 62 ms window per B1 Section 8.2 pacing rule.
    const double burst_cap_bytes = rate_bytes_per_ns * 62.0e6;
    if (!initialized_) {
        tokens_bytes_ = burst_cap_bytes;
        last_ns_ = now_ns;
        initialized_ = true;
    } else if (now_ns > last_ns_) {
        const double elapsed_ns = double(now_ns - last_ns_);
        tokens_bytes_ = std::min(burst_cap_bytes, tokens_bytes_ + elapsed_ns * rate_bytes_per_ns);
        last_ns_ = now_ns;
    }

    tokens_bytes_ -= double(bytes);
    if (tokens_bytes_ >= 0.0) return 0;
    const double deficit = -tokens_bytes_;
    return uint64_t(std::ceil(deficit / rate_bytes_per_ns));
}

bool DramPacer::validate_power_request(uint32_t power_mode, uint32_t active_cols,
                                       std::string &err) const {
    if (active_cols != 1u && active_cols != 2u && active_cols != 4u && active_cols != 8u) {
        err = "invalid XDNA 2 column partition count (allowed: 1, 2, 4, 8)";
        return false;
    }
    if (power_mode > POWER_MODE_TURBO) {
        err = "invalid amdxdna_power_mode_type value";
        return false;
    }
    if (policy_.gpu_active) {
        if (power_mode == POWER_MODE_HIGH || power_mode == POWER_MODE_TURBO) {
            err = "refusing DPM7/HIGH/TURBO NPU power mode while GPU is active (100 W PPT thermal "
                  "isolation policy)";
            return false;
        }
        if (active_cols > policy_.max_cols_when_gpu_active) {
            err = "requested active_cols=" + std::to_string(active_cols) +
                  " exceeds GPU-active thermal/DRAM cap (" +
                  std::to_string(policy_.max_cols_when_gpu_active) + " cols)";
            return false;
        }
    } else if (active_cols > policy_.max_cols_when_gpu_idle) {
        err = "requested active_cols exceeds device column count";
        return false;
    }
    return true;
}

bool load_and_verify_aot_manifest(const std::string &aot_dir, AotManifest &out, std::string &err) {
    if (aot_dir.empty()) {
        err = "AOT artifact directory is empty; refusing CPU/GPU fallback. Build pure BF16 "
              "xclbin/switches with pinned "
              "FastFlowLM 1.0.17 MIT / XRT 2.25.0 / ngdxzy/mlir-aie@4143812c / Peano";
        return false;
    }
    const std::string manifest_path = aot_dir + "/manifest.json";
    const int fd = ::open(manifest_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "missing AOT manifest " + manifest_path +
              " (requires dev-PC AOT build with FastFlowLM 1.0.17 MIT, XRT 2.25.0, "
              "mlir-aie@4143812c, Peano 22.0.0.2026090201+a36c62b9)";
        return false;
    }
    std::string raw;
    char buf[16384];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed for AOT manifest " + manifest_path;
            return false;
        }
        if (raw.size() + size_t(r) > 1024ull * 1024ull) {
            ::close(fd);
            err = "AOT manifest exceeds 1 MiB size limit: " + manifest_path;
            return false;
        }
        raw.append(buf, size_t(r));
    }
    ::close(fd);
    hm::json::Value root;
    try {
        root = hm::json::parse(raw);
        out.fastflowlm_version = std::string(root.at("fastflowlm_version").string());
        out.fastflowlm_commit = std::string(root.at("fastflowlm_commit").string());
        out.fastflowlm_license = std::string(root.at("fastflowlm_license").string());
        out.aie_build_image = std::string(root.at("aie_build_image").string());
        out.xrt_version = std::string(root.at("xrt_version").string());
        out.mlir_aie_commit = std::string(root.at("mlir_aie_commit").string());
        out.peano_version = std::string(root.at("peano_version").string());
        out.precision = std::string(root.at("precision").string());
    } catch (const std::exception &e) {
        err = std::string("invalid AOT manifest.json: ") + e.what();
        return false;
    }

    if (out.fastflowlm_version != kPinnedFlmVersion ||
        out.fastflowlm_commit != kPinnedFlmCommit ||
        out.fastflowlm_license != kPinnedFlmLicense) {
        err = "AOT manifest FastFlowLM version/commit/license mismatch (expected 1.0.17 MIT @" +
              std::string(kPinnedFlmCommit) + ")";
        return false;
    }
    if (out.aie_build_image != kPinnedAieBuildImage) {
        err = "AOT manifest aie_build_image digest mismatch (expected " +
              std::string(kPinnedAieBuildImage) + ")";
        return false;
    }
    if (out.xrt_version != kPinnedXrtVersion) {
        err = "AOT manifest XRT version mismatch (expected " + std::string(kPinnedXrtVersion) +
              ", got " + out.xrt_version + ")";
        return false;
    }
    if (out.mlir_aie_commit != kPinnedMlirAieCommit &&
        out.mlir_aie_commit != std::string_view(kPinnedMlirAieCommit, 8)) {
        err = "AOT manifest mlir-aie commit mismatch (expected " +
              std::string(kPinnedMlirAieCommit) + ")";
        return false;
    }
    if (out.peano_version != kPinnedPeanoVersion) {
        err = "AOT manifest Peano version mismatch (expected " + std::string(kPinnedPeanoVersion) +
              ")";
        return false;
    }
    if (out.precision != kPureBf16PrecisionId) {
        err = "AOT manifest precision mismatch: expected '" + std::string(kPureBf16PrecisionId) +
              "', got '" + out.precision + "' (refusing lossy BFP16/INT8 artifacts)";
        return false;
    }

    const hm::json::Value *buckets = root.find("buckets");
    if (!buckets || buckets->kind != hm::json::Value::Kind::Array ||
        buckets->array.size() != kNumBuckets) {
        err = "AOT manifest must declare all 6 buckets (1/2/4/8/16/35s)";
        return false;
    }
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        const hm::json::Value &b = buckets->array[i];
        int64_t dur = 0;
        try {
            dur = b.at("duration_s").integer();
        } catch (const std::exception &e) {
            err = std::string("AOT manifest bucket duration_s invalid: ") + e.what();
            return false;
        }
        if (dur != int64_t(kBucketDurationsS[i])) {
            err = "AOT manifest bucket order/duration mismatch at index " + std::to_string(i) +
                  " (expected " + std::to_string(kBucketDurationsS[i]) + "s)";
            return false;
        }
        out.buckets[i].duration_s = uint32_t(dur);
        const hm::json::Value *xcl = b.find("xclbin");
        const hm::json::Value *sw = b.find("switches");
        if (!xcl || !sw) {
            err = "AOT manifest bucket " + std::to_string(dur) + "s missing xclbin or switches";
            return false;
        }
        if (!verify_artifact(aot_dir, *xcl, out.buckets[i].xclbin, err)) return false;
        if (!verify_artifact(aot_dir, *sw, out.buckets[i].switches, err)) return false;
    }

    const hm::json::Value *dec = root.find("dec_one");
    if (!dec || dec->kind != hm::json::Value::Kind::Object) {
        err = "AOT manifest missing dec_one artifact entry";
        return false;
    }
    const hm::json::Value *dx = dec->find("xclbin");
    const hm::json::Value *ds = dec->find("switches");
    if (!dx || !ds) {
        err = "AOT manifest dec_one missing xclbin or switches";
        return false;
    }
    if (!verify_artifact(aot_dir, *dx, out.dec_one_xclbin, err)) return false;
    if (!verify_artifact(aot_dir, *ds, out.dec_one_switches, err)) return false;
    return true;
}

} // namespace hm::audio::xdna2
