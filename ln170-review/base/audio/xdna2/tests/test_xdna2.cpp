#include "bucket_plan.hpp"
#include "ctc_spec.hpp"
#include "halomesh_audio_xdna2_abi.h"
#include "json.hpp"
#include "runtime.hpp"
#include "sha256.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK FAILED: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

using namespace hm::audio::xdna2;

// ---------------------------------------------------------------------------
// 1. Test-only BF16/FP32 lane oracle for gemm_bf16_mac_elem_64.cc (NOT in plugin)
// ---------------------------------------------------------------------------

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Mirrors the exact 4-quadrant 8x8 outer-product mac_elem_64 loop in
// audio/xdna2/kernels/gemm_bf16_mac_elem_64.cc for mathematical verification.
void verify_model_gemm_bf16_16x16_mac_elem_64(const std::vector<uint16_t> &a_k16,
                                              const std::vector<uint16_t> &b_k16,
                                              std::vector<uint16_t> &c_quads, int k_dim) {
    std::array<float, 64> acc00{}, acc01{}, acc10{}, acc11{};
    for (int k = 0; k < k_dim; ++k) {
        const uint16_t *ak = a_k16.data() + size_t(k) * 16;
        const uint16_t *bk = b_k16.data() + size_t(k) * 16;
        for (int r = 0; r < 8; ++r) {
            const float a0 = bf16_to_f32(ak[r]);
            const float a1 = bf16_to_f32(ak[r + 8]);
            for (int c = 0; c < 8; ++c) {
                const float b0 = bf16_to_f32(bk[c]);
                const float b1 = bf16_to_f32(bk[c + 8]);
                acc00[size_t(r * 8 + c)] += a0 * b0;
                acc01[size_t(r * 8 + c)] += a0 * b1;
                acc10[size_t(r * 8 + c)] += a1 * b0;
                acc11[size_t(r * 8 + c)] += a1 * b1;
            }
        }
    }
    c_quads.resize(256);
    for (size_t i = 0; i < 64; ++i) {
        c_quads[0 + i] = f32_to_bf16_rne(acc00[i]);
        c_quads[64 + i] = f32_to_bf16_rne(acc01[i]);
        c_quads[128 + i] = f32_to_bf16_rne(acc10[i]);
        c_quads[192 + i] = f32_to_bf16_rne(acc11[i]);
    }
}

void test_mac_elem_64_tile_math() {
    // Test Cohere encoder K=768 and decoder K=1024 including Layer-11 massive activations (+/-800)
    // alongside tiny neighbors (0.015625) in the same 8-element block.
    for (int k_dim : {768, 1024}) {
        std::vector<uint16_t> a_k16(size_t(k_dim) * 16);
        std::vector<uint16_t> b_k16(size_t(k_dim) * 16);
        uint64_t rng = uint64_t(k_dim) ^ 0x9e3779b97f4a7c15ull;
        auto next_u32 = [&]() {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return uint32_t(rng >> 32);
        };
        for (size_t i = 0; i < a_k16.size(); ++i) {
            const float v = (float(int32_t(next_u32() % 2001u) - 1000) / 1000.0f) * 0.25f;
            a_k16[i] = f32_to_bf16_rne(v);
        }
        for (size_t i = 0; i < b_k16.size(); ++i) {
            const float v = (float(int32_t(next_u32() % 2001u) - 1000) / 1000.0f) * 0.25f;
            b_k16[i] = f32_to_bf16_rne(v);
        }
        // Inject massive activations (+/-800) and small neighbor values in one 8-element block.
        a_k16[0] = f32_to_bf16_rne(800.0f);
        a_k16[1] = f32_to_bf16_rne(0.015625f);
        a_k16[9] = f32_to_bf16_rne(-800.0f);
        b_k16[0] = f32_to_bf16_rne(0.015625f);
        b_k16[1] = f32_to_bf16_rne(1.0f);

        std::vector<uint16_t> c_quads;
        verify_model_gemm_bf16_16x16_mac_elem_64(a_k16, b_k16, c_quads, k_dim);

        // Compare every element of the 16x16 tile against naive BF16->FP32 matmul (0 ULP exact).
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < k_dim; ++k) {
                    acc += bf16_to_f32(a_k16[size_t(k) * 16 + size_t(r)]) *
                           bf16_to_f32(b_k16[size_t(k) * 16 + size_t(c)]);
                }
                const uint16_t want = f32_to_bf16_rne(acc);
                const int qr = r / 8;
                const int qc = c / 8;
                const int quad_idx = qr * 2 + qc;
                const uint16_t got =
                    c_quads[size_t(quad_idx) * 64 + size_t((r % 8) * 8 + (c % 8))];
                CHECK(got == want);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. SHA-256 & AOT Manifest integrity / path-traversal / precision tests
// ---------------------------------------------------------------------------

void test_sha256_and_aot_manifest() {
    // NIST FIPS 180-4 test vectors.
    CHECK(sha256_hex(nullptr, 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string abc = "abc";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(abc.data()), abc.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string multi =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrl"
        "mnopqrsmnopqrstnopqrstu";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(multi.data()), multi.size()) ==
          "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    // Synthetic AOT directory with all 6 buckets + dec_one.
    char tmpl[] = "/tmp/hm_xdna2_aot_XXXXXX";
    char *mk = ::mkdtemp(tmpl);
    CHECK(mk != nullptr);
    const std::string dir(mk);
    std::filesystem::create_directories(dir + "/xclbins");

    auto write_file = [](const std::string &path, const std::string &body) {
        std::ofstream f(path, std::ios::binary);
        f.write(body.data(), std::streamsize(body.size()));
        CHECK(f.good());
    };
    auto make_manifest_json = [&](const std::string &precision, const std::string &xrt_ver,
                                  const std::string &enc1_path_override, bool drop_last_bucket) {
        const std::array<int, 6> durs = {1, 2, 4, 8, 16, 35};
        std::ostringstream ss;
        ss << "{\n"
           << "  \"fastflowlm_version\": \"" << kPinnedFlmVersion << "\",\n"
           << "  \"fastflowlm_commit\": \"" << kPinnedFlmCommit << "\",\n"
           << "  \"fastflowlm_license\": \"" << kPinnedFlmLicense << "\",\n"
           << "  \"aie_build_image\": \"" << kPinnedAieBuildImage << "\",\n"
           << "  \"xrt_version\": \"" << xrt_ver << "\",\n"
           << "  \"mlir_aie_commit\": \"" << kPinnedMlirAieCommit << "\",\n"
           << "  \"peano_version\": \"" << kPinnedPeanoVersion << "\",\n"
           << "  \"precision\": \"" << precision << "\",\n"
           << "  \"buckets\": [\n";
        const size_t n_b = drop_last_bucket ? 5 : 6;
        for (size_t i = 0; i < n_b; ++i) {
            const int d = durs[i];
            const std::string xp =
                (i == 0 && !enc1_path_override.empty())
                    ? enc1_path_override
                    : ("xclbins/enc_" + std::to_string(d) + "s.xclbin");
            const std::string sp = "xclbins/enc_" + std::to_string(d) + "s.switches";
            const std::string xb = "xclbin-payload-" + std::to_string(d);
            const std::string sb = "switches-payload-" + std::to_string(d);
            if (i == 0 && !enc1_path_override.empty()) {
                // Keep real file for valid hash check so path-traversal guard is what triggers.
            } else {
                write_file(dir + "/" + xp, xb);
            }
            write_file(dir + "/" + sp, sb);
            const std::string xh =
                sha256_hex(reinterpret_cast<const uint8_t *>(xb.data()), xb.size());
            const std::string sh =
                sha256_hex(reinterpret_cast<const uint8_t *>(sb.data()), sb.size());
            if (i > 0) ss << ",\n";
            ss << "    {\"duration_s\": " << d << ", \"xclbin\": {\"path\": \"" << xp
               << "\", \"sha256\": \"" << xh << "\"}, \"switches\": {\"path\": \"" << sp
               << "\", \"sha256\": \"" << sh << "\"}}";
        }
        const std::string dxb = "dec-one-xclbin";
        const std::string dsb = "dec-one-switches";
        write_file(dir + "/xclbins/dec_one.xclbin", dxb);
        write_file(dir + "/xclbins/dec_one.switches", dsb);
        ss << "\n  ],\n"
           << "  \"dec_one\": {\n"
           << "    \"xclbin\": {\"path\": \"xclbins/dec_one.xclbin\", \"sha256\": \""
           << sha256_hex(reinterpret_cast<const uint8_t *>(dxb.data()), dxb.size()) << "\"},\n"
           << "    \"switches\": {\"path\": \"xclbins/dec_one.switches\", \"sha256\": \""
           << sha256_hex(reinterpret_cast<const uint8_t *>(dsb.data()), dsb.size()) << "\"}\n"
           << "  }\n}\n";
        return ss.str();
    };

    AotManifest man;
    std::string err;
    write_file(dir + "/manifest.json",
               make_manifest_json(kPureBf16PrecisionId, kPinnedXrtVersion, "", false));
    CHECK(load_and_verify_aot_manifest(dir, man, err));
    CHECK(man.buckets[5].duration_s == 35u);
    CHECK(man.precision == kPureBf16PrecisionId);

    // 1-byte tamper must fail SHA-256 verification.
    write_file(dir + "/xclbins/enc_4s.xclbin", "xclbin-payload-4-TAMPERED");
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("SHA-256 mismatch") != std::string::npos);

    // Lossy BFP16 precision in manifest must fail closed.
    write_file(dir + "/manifest.json", make_manifest_json("bfp16", kPinnedXrtVersion, "", false));
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("precision mismatch") != std::string::npos);

    // Stale XRT 2.21.75 must fail closed (must match pinned 2.25.0).
    write_file(dir + "/manifest.json",
               make_manifest_json(kPureBf16PrecisionId, "2.21.75", "", false));
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("XRT version mismatch") != std::string::npos);

    // Path traversal must fail closed before reading outside aot_dir.
    write_file(dir + "/manifest.json",
               make_manifest_json(kPureBf16PrecisionId, kPinnedXrtVersion, "../escape.xclbin",
                                  false));
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("unsafe artifact path") != std::string::npos);

    write_file(dir + "/manifest.json",
               make_manifest_json(kPureBf16PrecisionId, kPinnedXrtVersion, "/etc/hosts", false));
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("unsafe artifact path") != std::string::npos);

    // Missing bucket (only 5 of 6) must fail closed.
    write_file(dir + "/manifest.json",
               make_manifest_json(kPureBf16PrecisionId, kPinnedXrtVersion, "", true));
    CHECK(!load_and_verify_aot_manifest(dir, man, err));
    CHECK(err.find("6 buckets") != std::string::npos);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    CHECK(!ec);
}

// ---------------------------------------------------------------------------
// 3. Bucket planner (1/2/4/8/16/35s), MemTile L2, and DramPacer tests
// ---------------------------------------------------------------------------

void test_bucket_plan_and_pacer() {
    const auto &tbl = bucket_table();
    const std::array<uint32_t, 6> want_dur = {1u, 2u, 4u, 8u, 16u, 35u};
    const std::array<uint32_t, 6> want_mel = {101u, 201u, 401u, 801u, 1601u, 3501u};
    const std::array<uint32_t, 6> want_enc = {13u, 26u, 51u, 101u, 201u, 438u};
    for (size_t i = 0; i < 6; ++i) {
        CHECK(tbl[i].duration_s == want_dur[i]);
        CHECK(tbl[i].mel_frames_cap == want_mel[i]);
        CHECK(tbl[i].enc_frames == want_enc[i]);
    }
    CHECK(tbl[2].cross_kv_fits_memtile);  // 4s: 51 * 16 KiB = 816 KiB <= 3.5 MiB
    CHECK(tbl[4].cross_kv_fits_memtile);  // 16s: 201 * 16 KiB = 3,216 KiB <= 3.5 MiB
    CHECK(!tbl[5].cross_kv_fits_memtile); // 35s: 438 * 16 KiB = 7,008 KiB > 3.5 MiB

    BucketSelection sel{};
    std::string err;
    CHECK(select_bucket(2, 1, 10, sel, err) && sel.bucket.duration_s == 1u);
    CHECK(select_bucket(101, 100, 10, sel, err) && sel.bucket.duration_s == 1u);
    CHECK(select_bucket(102, 101, 10, sel, err) && sel.bucket.duration_s == 2u);
    CHECK(select_bucket(401, 400, 20, sel, err) && sel.bucket.duration_s == 4u &&
          sel.kv_fits_memtile_l2);
    CHECK(select_bucket(801, 800, 30, sel, err) && sel.bucket.duration_s == 8u);
    CHECK(select_bucket(1601, 1600, 56, sel, err) && sel.bucket.duration_s == 16u &&
          !sel.kv_fits_memtile_l2); // 3,216 KiB + 448 KiB = 3,664 KiB > 3,584 KiB (3.5 MiB)
    CHECK(select_bucket(3501, 3500, 128, sel, err) && sel.bucket.duration_s == 35u &&
          !sel.kv_fits_memtile_l2);

    // Invalid boundaries fail closed.
    CHECK(!select_bucket(0, 0, 10, sel, err));
    CHECK(!select_bucket(1, 1, 10, sel, err));
    CHECK(!select_bucket(3502, 3501, 10, sel, err));
    CHECK(!select_bucket(401, 0, 10, sel, err));
    CHECK(!select_bucket(401, 401, 10, sel, err));

    // Reconciled 4s chunk DRAM comparison: CTC-Spec (5 passes) saves >1.3 GB vs AR (14 passes).
    CHECK(select_bucket(401, 400, 20, sel, err));
    const uint64_t ar_bytes = estimate_chunk_bf16_bytes(sel, 14, false, 1);
    const uint64_t ctc_bytes = estimate_chunk_bf16_bytes(sel, 5, true, 1);
    CHECK(ar_bytes > ctc_bytes + 1300000000ull);

    // Precision policy parser: Pure BF16 only.
    PrecisionMode pm{};
    CHECK(parse_precision_mode(nullptr, pm, err) && pm == PrecisionMode::PureBf16MacElem64);
    CHECK(parse_precision_mode("bf16", pm, err) && pm == PrecisionMode::PureBf16MacElem64);
    CHECK(parse_precision_mode("bf16_mac_elem_64", pm, err));
    CHECK(!parse_precision_mode("bfp16", pm, err));
    CHECK(!parse_precision_mode("bfp16_2term", pm, err));
    CHECK(!parse_precision_mode("int8", pm, err));

    // Pacer: GPU-active policy blocks DPM7/HIGH/TURBO and >2 cols, paces bursts > 2.436 GB/s.
    DramPacer pacer;
    CHECK(!pacer.validate_power_request(POWER_MODE_HIGH, 2, err));
    CHECK(!pacer.validate_power_request(POWER_MODE_TURBO, 1, err));
    CHECK(!pacer.validate_power_request(POWER_MODE_LOW, 8, err));
    CHECK(!pacer.validate_power_request(POWER_MODE_LOW, 3, err));
    CHECK(pacer.validate_power_request(POWER_MODE_LOW, 2, err));
    CHECK(pacer.validate_power_request(POWER_MODE_LOW, 1, err));

    // 62 ms burst at 2.436 GB/s = ~151.032 MB; 100 MB has 0 wait, 300 MB incurs > 50 ms wait.
    CHECK(pacer.consume_bytes(100000000ull, 1000000000ull) == 0ull);
    const uint64_t wait_ns = pacer.consume_bytes(300000000ull, 1000000000ull);
    CHECK(wait_ns > 50000000ull);

    PacingPolicy idle_pol{};
    idle_pol.gpu_active = false;
    pacer.set_policy(idle_pol);
    CHECK(pacer.validate_power_request(POWER_MODE_HIGH, 8, err));
    CHECK(pacer.consume_bytes(500000000ull, 2000000000ull) == 0ull);
}

// ---------------------------------------------------------------------------
// 4. Linux amdxdna runtime, firmware gate, CVE SYNC_BO bounds & explicit_bzero
// ---------------------------------------------------------------------------

struct FakeKernelState {
    mode_t mode = S_IFCHR | 0660;
    uint32_t fw_major = 1;
    uint32_t fw_minor = 1;
    uint32_t fw_patch = 0;
    uint32_t fw_build = 42;
    uint16_t aie_cols = 8;
    uint16_t aie_rows = 4;
    uint32_t fatal_error_type = 0;
    uint32_t next_drm_handle = 10;

    int open_calls = 0;
    int close_calls = 0;
    int sync_ioctl_calls = 0;
    int power_ioctl_calls = 0;
    int gem_close_calls = 0;
    uint8_t last_power_mode = 0xffu;
    amdxdna_drm_sync_bo last_sync{};

    std::unordered_map<uint32_t, std::vector<uint8_t>> bo_backing;
    std::unordered_map<void *, uint32_t> ptr_to_drm;
    bool last_unmapped_was_all_zero = false;
};

int fake_open(const char *, int, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    ++s->open_calls;
    return 42;
}

int fake_close(int, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    ++s->close_calls;
    return 0;
}

int fake_fstat(int, struct stat *st, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    std::memset(st, 0, sizeof(*st));
    st->st_mode = s->mode;
    return 0;
}

int fake_ioctl(int, unsigned long req, void *arg, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    if (req == DRM_IOCTL_AMDXDNA_GET_INFO) {
        auto *gi = static_cast<amdxdna_drm_get_info *>(arg);
        if (gi->param == DRM_AMDXDNA_QUERY_FIRMWARE_VERSION) {
            auto *fw = reinterpret_cast<amdxdna_drm_query_firmware_version *>(gi->buffer);
            fw->major = s->fw_major;
            fw->minor = s->fw_minor;
            fw->patch = s->fw_patch;
            fw->build = s->fw_build;
            return 0;
        }
        if (gi->param == DRM_AMDXDNA_QUERY_AIE_METADATA) {
            auto *m = reinterpret_cast<amdxdna_drm_query_aie_metadata *>(gi->buffer);
            m->cols = s->aie_cols;
            m->rows = s->aie_rows;
            m->version.major = 2;
            m->version.minor = 0;
            return 0;
        }
        errno = EINVAL;
        return -1;
    }
    if (req == DRM_IOCTL_AMDXDNA_GET_ARRAY) {
        auto *arr = static_cast<amdxdna_drm_get_array *>(arg);
        if (arr->param == DRM_AMDXDNA_HW_CONTEXT_ALL) {
            auto *ents = reinterpret_cast<amdxdna_drm_hwctx_entry *>(arr->buffer);
            arr->num_element = 1;
            std::memset(&ents[0], 0, sizeof(ents[0]));
            ents[0].context_id = 7;
            ents[0].fatal_error_type = s->fatal_error_type;
            return 0;
        }
        errno = EINVAL;
        return -1;
    }
    if (req == DRM_IOCTL_AMDXDNA_SET_STATE) {
        auto *st = static_cast<amdxdna_drm_set_state *>(arg);
        if (st->param == DRM_AMDXDNA_SET_POWER_MODE) {
            auto *pm = reinterpret_cast<amdxdna_drm_set_power_mode *>(st->buffer);
            ++s->power_ioctl_calls;
            s->last_power_mode = pm->power_mode;
            return 0;
        }
        errno = EINVAL;
        return -1;
    }
    if (req == DRM_IOCTL_AMDXDNA_CREATE_BO) {
        auto *cbo = static_cast<amdxdna_drm_create_bo *>(arg);
        if (cbo->type != AMDXDNA_BO_SHMEM || cbo->size == 0) {
            errno = EINVAL;
            return -1;
        }
        const uint32_t h = s->next_drm_handle++;
        cbo->handle = h;
        s->bo_backing[h].assign(size_t(cbo->size), 0);
        return 0;
    }
    if (req == DRM_IOCTL_AMDXDNA_GET_BO_INFO) {
        auto *bi = static_cast<amdxdna_drm_get_bo_info *>(arg);
        if (s->bo_backing.find(bi->handle) == s->bo_backing.end()) {
            errno = ENOENT;
            return -1;
        }
        bi->map_offset = uint64_t(bi->handle) * 4096ull;
        bi->xdna_addr = 0x10000000ull + uint64_t(bi->handle) * 0x100000ull;
        return 0;
    }
    if (req == DRM_IOCTL_AMDXDNA_SYNC_BO) {
        auto *sbo = static_cast<amdxdna_drm_sync_bo *>(arg);
        ++s->sync_ioctl_calls;
        s->last_sync = *sbo;
        return 0;
    }
    if (req == DRM_IOCTL_GEM_CLOSE) {
        auto *gc = static_cast<drm_gem_close *>(arg);
        ++s->gem_close_calls;
        s->bo_backing.erase(gc->handle);
        return 0;
    }
    errno = ENOTTY;
    return -1;
}

void *fake_mmap(void *, size_t len, int, int, int, off_t off, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    const uint32_t h = uint32_t(off / 4096);
    auto it = s->bo_backing.find(h);
    if (it == s->bo_backing.end() || it->second.size() < len) return MAP_FAILED;
    void *ptr = it->second.data();
    s->ptr_to_drm[ptr] = h;
    return ptr;
}

int fake_munmap(void *addr, size_t len, void *user) {
    auto *s = static_cast<FakeKernelState *>(user);
    const auto *bytes = static_cast<const uint8_t *>(addr);
    bool all_zero = true;
    for (size_t i = 0; i < len; ++i) {
        if (bytes[i] != 0) {
            all_zero = false;
            break;
        }
    }
    s->last_unmapped_was_all_zero = all_zero;
    s->ptr_to_drm.erase(addr);
    return 0;
}

KernelSyscallOps make_fake_ops(FakeKernelState &st) {
    KernelSyscallOps ops;
    ops.open_fn = fake_open;
    ops.close_fn = fake_close;
    ops.fstat_fn = fake_fstat;
    ops.ioctl_fn = fake_ioctl;
    ops.mmap_fn = fake_mmap;
    ops.munmap_fn = fake_munmap;
    ops.user = &st;
    return ops;
}

void test_amdxdna_runtime_and_bounded_sync() {
    std::string err;

    // 1. Non-char device rejected fail-closed.
    {
        FakeKernelState st;
        st.mode = S_IFREG | 0644;
        AmdxdnaDevice dev;
        CHECK(dev.open("/dev/accel/accel0", make_fake_ops(st), err) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(!dev.is_open());
        CHECK(st.close_calls == 1);
    }

    // 2. Firmware < 1.1.0.0 rejected fail-closed.
    {
        FakeKernelState st;
        st.fw_major = 1;
        st.fw_minor = 0;
        AmdxdnaDevice dev;
        CHECK(dev.open("/dev/accel/accel0", make_fake_ops(st), err) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(err.find("1.1.0.0") != std::string::npos);
        CHECK(!dev.is_open());
    }

    // 3. Valid XDNA 2 open, health probe, DPM policy, CVE SYNC_BO bounds, and explicit_bzero.
    FakeKernelState st;
    AmdxdnaDevice dev;
    CHECK(dev.open("/dev/accel/accel0", make_fake_ops(st), err) == HM_AUDIO_OK);
    CHECK(dev.is_open());
    CHECK(dev.info().aie_cols == 8 && dev.info().aie_rows == 4);

    uint32_t fw_maj = 0, fw_min = 0, fatal = 99;
    CHECK(dev.probe_health(fw_maj, fw_min, fatal, err) == HM_AUDIO_OK);
    CHECK(fw_maj == 1 && fw_min == 1 && fatal == 0);

    st.fatal_error_type = 7;
    CHECK(dev.probe_health(fw_maj, fw_min, fatal, err) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(fatal == 7);
    st.fatal_error_type = 0;

    // Power policy enforcement: GPU active refuses HIGH / 8 cols BEFORE ioctl!
    DramPacer pacer;
    CHECK(dev.set_power_mode(POWER_MODE_HIGH, 8, pacer, err) == HM_AUDIO_ERR_INVALID);
    CHECK(st.power_ioctl_calls == 0);
    CHECK(dev.set_power_mode(POWER_MODE_LOW, 2, pacer, err) == HM_AUDIO_OK);
    CHECK(st.power_ioctl_calls == 1 && st.last_power_mode == POWER_MODE_LOW);

    // BO create, fill with simulated voice/mel bytes, test CVE-2026-89978/139671 bounds.
    uint64_t bo_handle = 0;
    void *bo_ptr = nullptr;
    constexpr uint64_t kBoSize = 65536ull;
    CHECK(dev.bo_create(kBoSize, HM_AUDIO_BO_KIND_MEL_BF16, HM_AUDIO_BO_HOST_MAP, bo_handle,
                        &bo_ptr, err) == HM_AUDIO_OK);
    CHECK(bo_handle != 0 && bo_ptr != nullptr);
    std::memset(bo_ptr, 0xa5, size_t(kBoSize));

    // All invalid sync calls MUST fail closed with ZERO kernel ioctls issued!
    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_TO_DEVICE, 0, 0, err) == HM_AUDIO_ERR_INVALID);
    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_TO_DEVICE, kBoSize, 1, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_TO_DEVICE, kBoSize - 16, 32, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_TO_DEVICE,
                      std::numeric_limits<uint64_t>::max() - 15ull, 32ull, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(dev.bo_sync(bo_handle, 2u, 0, 4096, err) == HM_AUDIO_ERR_INVALID);
    CHECK(dev.bo_sync(999999ull, HM_AUDIO_BO_SYNC_TO_DEVICE, 0, 4096, err) == HM_AUDIO_ERR_INVALID);
    CHECK(st.sync_ioctl_calls == 0);

    // Valid TO_DEVICE and FROM_DEVICE syncs issue exact kernel structs.
    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_TO_DEVICE, 4096, 8192, err) == HM_AUDIO_OK);
    CHECK(st.sync_ioctl_calls == 1);
    CHECK(st.last_sync.direction == SYNC_DIRECT_TO_DEVICE);
    CHECK(st.last_sync.offset == 4096 && st.last_sync.size == 8192);

    CHECK(dev.bo_sync(bo_handle, HM_AUDIO_BO_SYNC_FROM_DEVICE, 0, kBoSize, err) == HM_AUDIO_OK);
    CHECK(st.sync_ioctl_calls == 2);
    CHECK(st.last_sync.direction == SYNC_DIRECT_FROM_DEVICE);
    CHECK(st.last_sync.offset == 0 && st.last_sync.size == kBoSize);

    // bo_destroy MUST explicit_bzero the voice/mel buffer before munmap + GEM_CLOSE.
    CHECK(dev.bo_destroy(bo_handle, err) == HM_AUDIO_OK);
    CHECK(st.last_unmapped_was_all_zero);
    CHECK(st.gem_close_calls == 1);
    CHECK(dev.find_bo(bo_handle) == nullptr);
}

// ---------------------------------------------------------------------------
// 5. Real dlopen ABI v1 + v2 & fail-closed plugin tests on libhalomesh_audio_xdna2.so
// ---------------------------------------------------------------------------

void test_plugin_abi_and_fail_closed() {
    void *dl = ::dlopen(HALOMESH_XDNA2_PLUGIN, RTLD_NOW | RTLD_LOCAL);
    CHECK(dl != nullptr);

    const auto *v1 = static_cast<const hm_audio_npu_vtable_t *>(::dlsym(dl, "hm_audio_xdna2_backend"));
    CHECK(v1 != nullptr);
    CHECK(v1->abi_version == HM_AUDIO_ABI_VERSION);
    CHECK(v1->load != nullptr && v1->unload != nullptr && v1->transcribe_features != nullptr);

    const auto *v2 =
        static_cast<const hm_audio_npu_vtable_v2_t *>(::dlsym(dl, "hm_audio_xdna2_backend_v2"));
    CHECK(v2 != nullptr);
    CHECK(v2->abi_version == HM_AUDIO_ABI_VERSION_V2);
    CHECK(v2->struct_size == sizeof(hm_audio_npu_vtable_v2_t));
    CHECK(v2->load != nullptr && v2->unload != nullptr && v2->transcribe_features != nullptr);
    CHECK(v2->query_caps != nullptr && v2->probe_health != nullptr && v2->set_power_mode != nullptr);
    CHECK(v2->bo_create != nullptr && v2->bo_destroy != nullptr && v2->bo_sync != nullptr);
    CHECK(v2->session_open != nullptr && v2->session_push_chunk != nullptr &&
          v2->session_decode_batch != nullptr);
    CHECK(v2->fence_wait != nullptr && v2->session_cancel != nullptr &&
          v2->session_close != nullptr);
    CHECK(v2->remote == nullptr);

    // Static capability query must require native BF16 and NOT enable lossy BFP16 by default.
    uint64_t caps = 0, sram = 0;
    uint32_t max_b = 0, max_k = 0;
    char err[512] = {0};
    CHECK(v2->query_caps(nullptr, &caps, &max_b, &max_k, &sram, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK((caps & HM_AUDIO_CAP_V2) != 0);
    CHECK((caps & HM_AUDIO_CAP_NATIVE_BF16) != 0);
    CHECK((caps & HM_AUDIO_CAP_CTC_SPEC_K8) != 0);
    CHECK((caps & HM_AUDIO_CAP_ZERO_COPY_BO) != 0);
    CHECK((caps & HM_AUDIO_CAP_POWER_PACING) != 0);
    CHECK((caps & HM_AUDIO_CAP_OPTIN_BFP16) == 0);
    CHECK(max_b == 16u && max_k == 8u && sram == kMemTileTotalBytes);

    // Reject lossy precision env fail-closed.
    ::setenv("HALOMESH_AUDIO_PRECISION", "bfp16", 1);
    void *ctx = reinterpret_cast<void *>(0x1);
    CHECK(v2->load("/nonexistent", &ctx, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(ctx == nullptr);
    CHECK(std::strstr(err, "BF16") != nullptr);
    ::unsetenv("HALOMESH_AUDIO_PRECISION");

    // Null contexts fail closed without crashing.
    CHECK(v2->bo_sync(nullptr, 1, HM_AUDIO_BO_SYNC_TO_DEVICE, 0, 64, err, sizeof(err)) ==
          HM_AUDIO_ERR_INVALID);
    hm_audio_session_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    uint64_t sid = 1;
    CHECK(v2->session_open(nullptr, &scfg, &sid, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);

    // If real model is available and no NPU hardware is attached, load MUST fail closed with
    // HM_AUDIO_ERR_NPU_UNAVAILABLE and refuse CPU/GPU fallback.
    const char *mdir = std::getenv("HALOMESH_COHERE_MODEL");
    if (mdir && *mdir) {
        ::setenv("HALOMESH_AUDIO_DEVICE", "/nonexistent/accel0", 1);
        ctx = reinterpret_cast<void *>(0x1);
        std::memset(err, 0, sizeof(err));
        CHECK(v2->load(mdir, &ctx, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(ctx == nullptr);
        CHECK(std::strstr(err, "fallback") != nullptr);
        ::unsetenv("HALOMESH_AUDIO_DEVICE");
    }

#ifdef HALOMESH_XDNA2_HAS_XRT
    CHECK(XrtAotExecutor::compiled_with_xrt());
#else
    CHECK(!XrtAotExecutor::compiled_with_xrt());
#endif
    ::dlclose(dl);
}

// ---------------------------------------------------------------------------
// 6. Malformed checkpoint rejection tests (negative tests for 939-tensor gate)
// ---------------------------------------------------------------------------

void test_malformed_checkpoints() {
    char tmpl[] = "/tmp/hm_xdna2_ckpt_XXXXXX";
    char *mk = ::mkdtemp(tmpl);
    CHECK(mk != nullptr);
    const std::string dir(mk);

    {
        std::ofstream f(dir + "/config.json", std::ios::binary);
        f << R"({"model_type":"cohere_asr_v2","dtype":"bfloat16","tie_word_embeddings":true,)"
             R"("encoder_config":{"hidden_size":768,"num_hidden_layers":24,"num_attention_heads":8,)"
             R"("intermediate_size":2304,"conv_kernel_size":9,"subsampling_factor":8,"num_mel_bins":128},)"
             R"("decoder_config":{"vocab_size":16384,"hidden_size":1024,"num_hidden_layers":4,)"
             R"("num_attention_heads":8,"num_key_value_heads":4,"head_dim":128,"intermediate_size":3072,"eos_token_id":3},)"
             R"("alignment_head_config":{"word_timestamp_layer":8,"vocab_size":14965,)"
             R"("word_boundary_layer":18,"hidden_size":256,"kernel_size":5}})";
    }

    auto write_st = [&](const std::string &hjson, uint64_t payload_bytes) {
        const std::string p = dir + "/model.safetensors";
        const uint64_t hlen = uint64_t(hjson.size());
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&hlen), 8);
        f.write(hjson.data(), std::streamsize(hjson.size()));
        f.close();
        CHECK(::truncate(p.c_str(), off_t(8 + hlen + payload_bytes)) == 0);
    };

    WeightAuditSummary sum;
    std::string err;

    // Non-BF16 weight tensor rejected.
    write_st(R"({"encoder.final_norm.weight":{"dtype":"F16","shape":[768],"data_offsets":[0,1536]}})",
             1536);
    CHECK(!validate_full_checkpoint(dir, sum, nullptr, err));
    CHECK(err.find("non-BF16") != std::string::npos);

    // Partial tensor count (only 2 tensors instead of 939) rejected.
    write_st(R"({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[8,16]}})",
             16);
    CHECK(!validate_full_checkpoint(dir, sum, nullptr, err));
    CHECK(err.find("939/915/24") != std::string::npos);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    CHECK(!ec);
}

// ---------------------------------------------------------------------------
// 7. Real checkpoint tests: 939-tensor audit, 56 sample prompts, K=8 CTC-Spec
// ---------------------------------------------------------------------------

// Test-only greedy verify runner proving 100% bit-exact parity vs K=1 AR decode.
std::vector<uint32_t> run_ctc_spec_exact_parity_test(const std::vector<uint32_t> &target_tokens,
                                                     const CtcDraftSequence &draft,
                                                     const CohereTokenizer &tok,
                                                     CtcSpecConfig cfg, uint32_t &out_passes,
                                                     bool &out_spec_enabled_end) {
    CtcSpecSession sess(cfg);
    std::vector<uint32_t> emitted;
    uint32_t kv_len = 6u; // after 6-token prompt prefill
    size_t pos = 0;
    const uint32_t eos_id = tok.eos_token_id();
    std::string err;

    while (pos < target_tokens.size()) {
        std::vector<uint32_t> proposed;
        sess.propose_draft(draft, tok, proposed);

        // Simulated deterministic greedy AED oracle matching K=1 autoregressive target_tokens.
        // Position 0 predicts target_tokens[pos]; position j+1 predicts target_tokens[pos+j+1]
        // as long as prefix draft[0..j] matches target_tokens[pos..pos+j] (otherwise arbitrary
        // divergent token that MUST be discarded by atomic KV rollback).
        std::vector<uint32_t> npu_out(proposed.size() + 1, eos_id);
        npu_out[0] = target_tokens[pos];
        bool prefix_exact = true;
        for (size_t j = 0; j < proposed.size(); ++j) {
            if (prefix_exact && target_tokens[pos + j] != eos_id &&
                proposed[j] == target_tokens[pos + j]) {
                npu_out[j + 1] =
                    (pos + j + 1 < target_tokens.size()) ? target_tokens[pos + j + 1] : eos_id;
            } else {
                prefix_exact = false;
                // Inject bogus token after mismatch to prove verifier never emits it.
                npu_out[j + 1] = 42u;
            }
        }

        CtcVerifyResult vr;
        CHECK(sess.verify_greedy_step(proposed, npu_out.data(), npu_out.size(), kv_len, tok, vr,
                                      err));
        CHECK(vr.emitted_tokens.size() >= 1 && vr.emitted_tokens.size() <= proposed.size() + 1);
        CHECK(vr.kv_len_after == kv_len + uint32_t(vr.emitted_tokens.size()));
        kv_len = vr.kv_len_after;

        for (uint32_t id : vr.emitted_tokens) emitted.push_back(id);
        pos += vr.emitted_tokens.size();
        if (vr.hit_eos) break;
    }

    out_passes = sess.total_passes();
    out_spec_enabled_end = sess.spec_enabled();
    return emitted;
}

void test_real_cohere_checkpoint(const std::string &model_dir) {
    // 1. Full 939-tensor read-only BF16 audit.
    WeightAuditSummary sum;
    std::string err;
    CHECK(validate_full_checkpoint(model_dir, sum, nullptr, err));
    CHECK(sum.total_tensors == 939);
    CHECK(sum.bf16_tensors == 915);
    CHECK(sum.i64_counters == 24);
    CHECK(sum.file_size == 912147414ull);
    CHECK(sum.encoder_bf16_bytes == 715698176ull);
    CHECK(sum.dec_step_active_bytes == 151025664ull);
    CHECK(sum.dec_once_chunk_bytes == 18350080ull);
    CHECK(sum.dec_total_bytes == 169375744ull);
    CHECK(sum.aux_ctc_head_bytes == 23016170ull);

    WeightBoLayout bo_layout;
    CHECK(plan_weight_bos(sum, true, kDefaultPinnedRamBudgetBytes, bo_layout, err));
    CHECK(bo_layout.fits_ram_budget);
    CHECK(bo_layout.total_pinned_bytes > 1100000000ull &&
          bo_layout.total_pinned_bytes < kDefaultPinnedRamBudgetBytes);
    // Tight budget below pinned requirement fails closed.
    CHECK(!plan_weight_bos(sum, true, 512ull * 1024 * 1024, bo_layout, err));

    // 2. Real tokenizer + all 28 samples x 2 modes prompt IDs from tests/samples.json.
    CohereTokenizer tok;
    CHECK(tok.load(model_dir, err));
    CHECK(tok.alignment_mapped_count() == 14716u);
    CHECK(tok.eos_token_id() == 3u);

    {
        std::ifstream sf(model_dir + "/tests/samples.json", std::ios::binary);
        CHECK(sf.good());
        std::ostringstream ss;
        ss << sf.rdbuf();
        const hm::json::Value root = hm::json::parse(ss.str());
        const auto &samples = root.at("samples").array;
        CHECK(samples.size() == 28u);
        for (const auto &s : samples) {
            const std::string lang(s.at("language").string());
            const auto &outputs = s.at("outputs");
            for (int mode = 0; mode <= 1; ++mode) {
                const char *mkey = (mode == HM_AUDIO_VERBATIM) ? "verbatim" : "clean";
                const auto &want_arr = outputs.at(mkey).at("decoder_prompt_ids").array;
                CHECK(want_arr.size() == 6u);
                std::array<uint32_t, 6> got{};
                CHECK(tok.build_prompt_ids(lang.c_str(), mode, got, err));
                for (size_t k = 0; k < 6; ++k) CHECK(got[k] == uint32_t(want_arr[k].integer()));
            }
        }
    }

    // Auto-language (NULL -> unklang=21) and invalid language/mode fail closed.
    std::array<uint32_t, 6> auto_p{};
    CHECK(tok.build_prompt_ids(nullptr, HM_AUDIO_VERBATIM, auto_p, err));
    CHECK(auto_p[5] == 21u);
    CHECK(!tok.build_prompt_ids("zz", HM_AUDIO_VERBATIM, auto_p, err));
    CHECK(!tok.build_prompt_ids("en", 99, auto_p, err));

    // Detokenizer: special tokens stripped, ▁ -> space, leading space stripped, <0xXX> UTF-8 bytes.
    const uint32_t id_hey = tok.find_decoder_id("\xe2\x96\x81" "Hey");
    const uint32_t id_comma = tok.find_decoder_id(",");
    const uint32_t id_space_i = tok.find_decoder_id("\xe2\x96\x81" "I");
    const uint32_t id_byte_c3 = tok.find_decoder_id("<0xC3>");
    const uint32_t id_byte_a9 = tok.find_decoder_id("<0xA9>");
    CHECK(id_hey != kInvalidTokenId && id_comma != kInvalidTokenId &&
          id_space_i != kInvalidTokenId && id_byte_c3 != kInvalidTokenId &&
          id_byte_a9 != kInvalidTokenId);
    // Generated token stream (post-prompt): special tokens skipped, ▁ -> space, single leading
    // space stripped (tokenizer.json Strip start=1, stop=0), <0xXX> decoded, EOS terminates.
    const std::vector<uint32_t> detok_ids = {
        7u, 4u, 5u, 221u, 62u, id_hey, id_comma, id_space_i, id_byte_c3, id_byte_a9, 3u,
        id_hey, // trailing token after EOS must be ignored
    };
    std::string text;
    CHECK(tok.detokenize(detok_ids.data(), detok_ids.size(), text, err));
    CHECK(text == "Hey, I\xc3\xa9"); // UTF-8 "Hey, Ié"

    // 3. CTC frame collapse (repeats + blank 14964 + <unk> 0 + sparse gap 912).
    const auto find_aln_id = [&](std::string_view piece) -> uint32_t {
        for (uint32_t cid = 0; cid < kAlignmentCtcClasses; ++cid) {
            if (tok.alignment_piece(cid) == piece) return cid;
        }
        return kInvalidTokenId;
    };
    const uint32_t c_hey = find_aln_id("\xe2\x96\x81" "hey");
    const uint32_t c_i = find_aln_id("\xe2\x96\x81" "i");
    const uint32_t c_think = find_aln_id("\xe2\x96\x81" "think");
    const uint32_t c_we = find_aln_id("\xe2\x96\x81" "we");
    const uint32_t c_should = find_aln_id("\xe2\x96\x81" "should");
    const uint32_t c_deploy = find_aln_id("\xe2\x96\x81" "deploy");
    const uint32_t c_that = find_aln_id("\xe2\x96\x81" "that");
    const uint32_t c_change = find_aln_id("\xe2\x96\x81" "change");
    const uint32_t c_today = find_aln_id("\xe2\x96\x81" "today");
    CHECK(c_hey != kInvalidTokenId && c_i != kInvalidTokenId && c_think != kInvalidTokenId &&
          c_we != kInvalidTokenId && c_should != kInvalidTokenId && c_deploy != kInvalidTokenId &&
          c_that != kInvalidTokenId && c_change != kInvalidTokenId && c_today != kInvalidTokenId);

    const std::vector<uint32_t> raw_frames = {
        kDefaultCtcBlankId, c_hey, c_hey, kDefaultCtcBlankId, 912u, 0u, c_i, c_think, c_think,
        kDefaultCtcBlankId, c_we, c_should, c_deploy, c_that, c_change, c_today, kDefaultCtcBlankId,
    };
    CtcDraftSequence collapsed;
    collapse_ctc_frames(raw_frames.data(), raw_frames.size(), kDefaultCtcBlankId, tok, collapsed);
    CHECK(collapsed.dec_ids.size() == 9u);

    // 4. Strictly causal alphanumeric resync + <|pnc|> cap rule on punctuated chat + EOS.
    auto dec_id = [&](std::string_view p) {
        const uint32_t id = tok.find_decoder_id(p);
        CHECK(id != kInvalidTokenId);
        return id;
    };
    const std::vector<uint32_t> target_chat = {
        dec_id("\xe2\x96\x81" "Hey"), dec_id(","), dec_id("\xe2\x96\x81" "I"),
        dec_id("\xe2\x96\x81" "think"), dec_id("\xe2\x96\x81" "we"),
        dec_id("\xe2\x96\x81" "should"), dec_id("\xe2\x96\x81" "deploy"),
        dec_id("\xe2\x96\x81" "that"), dec_id("\xe2\x96\x81" "change"),
        dec_id("\xe2\x96\x81" "today"), dec_id("."), tok.eos_token_id(),
    };

    CtcSpecConfig pnc_cfg{};
    pnc_cfg.k_verify = 8u;
    pnc_cfg.pnc_enabled = true;
    pnc_cfg.english_cap_i = true;
    uint32_t passes_chat = 0;
    bool enabled_end = false;
    const auto emitted_chat =
        run_ctc_spec_exact_parity_test(target_chat, collapsed, tok, pnc_cfg, passes_chat,
                                       enabled_end);
    CHECK(emitted_chat == target_chat); // 100% bit-exact greedy parity!
    // Expect big speedup over K=1 AR (12 tokens in <= 4 passes: tau >= 3.0!).
    CHECK(passes_chat <= 4u);

    // 5. HM_AUDIO_CLEAN dropped fillers ("um", "uh") resync via sliding 6-char suffix recovery.
    const std::vector<uint32_t> ctc_with_fillers = {
        dec_id("\xe2\x96\x81" "um"), dec_id("\xe2\x96\x81" "hey"), dec_id("\xe2\x96\x81" "uh"),
        dec_id("\xe2\x96\x81" "i"), dec_id("\xe2\x96\x81" "think"), dec_id("\xe2\x96\x81" "we"),
        dec_id("\xe2\x96\x81" "should"), dec_id("\xe2\x96\x81" "deploy"),
        dec_id("\xe2\x96\x81" "that"), dec_id("\xe2\x96\x81" "change"),
        dec_id("\xe2\x96\x81" "today"),
    };
    CtcDraftSequence clean_draft;
    build_ctc_draft_from_dec_ids(ctc_with_fillers.data(), ctc_with_fillers.size(), tok,
                                 clean_draft);
    uint32_t passes_clean = 0;
    const auto emitted_clean =
        run_ctc_spec_exact_parity_test(target_chat, clean_draft, tok, pnc_cfg, passes_clean,
                                       enabled_end);
    CHECK(emitted_clean == target_chat);
    // 4 opening filler/punct steps + 7-token burst ("we..today.") + EOS = 6 passes (vs 12 AR).
    CHECK(passes_clean <= 6u);
    CHECK(enabled_end);

    // 6. Adversarial 100% mismatch draft triggers rolling tau < 1.5 auto-disable cleanly while
    // keeping 100% exact greedy output parity.
    const std::vector<uint32_t> bad_draft_ids(16, dec_id("\xe2\x96\x81" "the"));
    CtcDraftSequence bad_draft;
    build_ctc_draft_from_dec_ids(bad_draft_ids.data(), bad_draft_ids.size(), tok, bad_draft);
    uint32_t passes_bad = 0;
    bool spec_still_on = true;
    const auto emitted_bad =
        run_ctc_spec_exact_parity_test(target_chat, bad_draft, tok, pnc_cfg, passes_bad,
                                       spec_still_on);
    CHECK(emitted_bad == target_chat);
    CHECK(!spec_still_on);
    CHECK(passes_bad == target_chat.size());
}

} // namespace

int main() {
    test_mac_elem_64_tile_math();
    test_sha256_and_aot_manifest();
    test_bucket_plan_and_pacer();
    test_amdxdna_runtime_and_bounded_sync();
    test_plugin_abi_and_fail_closed();
    test_malformed_checkpoints();

    const char *mdir = std::getenv("HALOMESH_COHERE_MODEL");
    if (mdir && *mdir) {
        test_real_cohere_checkpoint(mdir);
    } else {
        std::printf("xdna2 real-model checks skipped (set HALOMESH_COHERE_MODEL)\n");
    }
    std::printf("xdna2_unit: ok\n");
    return 0;
}
