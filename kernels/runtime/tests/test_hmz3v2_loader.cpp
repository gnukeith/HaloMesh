// Host verification suite for Slice 2 HMZ3-v2 loader, storage_unpack, TensorSide,
// binary/JSON index parsing, cross-version fail-closed rejection, and consumer math.
#include "runtime_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <openssl/sha.h>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hmrt;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

static std::vector<uint16_t> make_bf16_matrix(size_t n, uint64_t seed) {
    std::vector<uint16_t> out(n);
    uint64_t x = seed ? seed : 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t r = x * 0x2545f4914f6cdd1dULL;
        uint8_t exp = (r & 0xfu) == 0u ? uint8_t(110u + ((r >> 4) % 30u))
                                       : uint8_t(120u + ((r >> 4) % 7u));
        uint8_t mant = uint8_t((r >> 16) & 0x7fu);
        uint8_t sign = uint8_t((r >> 23) & 1u);
        out[i] = uint16_t((uint16_t(sign) << 15) | (uint16_t(exp) << 7) | mant);
    }
    return out;
}

static std::vector<uint8_t> encode_hmz3_v2_legacy(const std::vector<uint16_t> &words) {
    const uint64_t n = words.size();
    const uint64_t blocks = (n + 31u) / 32u;
    uint32_t hist[256]{};
    for (uint16_t w : words) ++hist[(w >> 7) & 0xffu];
    uint8_t best_first = 0;
    uint64_t best_hits = 0;
    for (unsigned f = 0; f <= 249u; ++f) {
        uint64_t h = 0;
        for (unsigned d = 0; d < 7u; ++d) h += hist[f + d];
        if (h > best_hits) {
            best_hits = h;
            best_first = uint8_t(f);
        }
    }
    std::vector<uint8_t> sm(n), exps;
    std::vector<uint32_t> planes(blocks * 3u, 0u), prefix(blocks, 0u);
    uint32_t esc = 0u;
    for (uint64_t b = 0; b < blocks; ++b) {
        prefix[b] = esc;
        uint32_t p0 = 0, p1 = 0, p2 = 0;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            uint64_t idx = b * 32u + lane;
            if (idx >= n) break;
            uint16_t w = words[idx];
            sm[idx] = uint8_t((w & 0x7fu) | ((w >> 8) & 0x80u));
            uint8_t e = uint8_t((w >> 7) & 0xffu);
            uint32_t code = 7u;
            if (e >= best_first && e < best_first + 7u) code = uint32_t(e - best_first);
            else {
                exps.push_back(e);
                ++esc;
            }
            if (code & 1u) p0 |= 1u << lane;
            if (code & 2u) p1 |= 1u << lane;
            if (code & 4u) p2 |= 1u << lane;
        }
        planes[b * 3u + 0u] = p0;
        planes[b * 3u + 1u] = p1;
        planes[b * 3u + 2u] = p2;
    }
    std::vector<uint8_t> out(40u + n + blocks * 12u + blocks * 4u + exps.size() + 1u, 0u);
    std::memcpy(out.data(), "HMZ3", 4);
    uint32_t ver = 2u;
    std::memcpy(out.data() + 4, &ver, 4);
    std::memcpy(out.data() + 8, &n, 8);
    out[16] = best_first;
    std::memcpy(out.data() + 24, &blocks, 8);
    uint64_t esc64 = exps.size();
    std::memcpy(out.data() + 32, &esc64, 8);
    size_t pos = 40u;
    std::memcpy(out.data() + pos, sm.data(), sm.size());
    pos += sm.size();
    std::memcpy(out.data() + pos, planes.data(), planes.size() * 4u);
    pos += planes.size() * 4u;
    std::memcpy(out.data() + pos, prefix.data(), prefix.size() * 4u);
    pos += prefix.size() * 4u;
    if (!exps.empty()) {
        std::memcpy(out.data() + pos, exps.data(), exps.size());
        pos += exps.size();
    }
    out[pos] = 0u;
    return out;
}

static std::vector<uint8_t> encode_v3(const std::vector<uint16_t> &words) {
    std::vector<uint8_t> out;
    check(hm::zip3v2_encode(words.data(), words.size(), out), "zip3v2_encode succeeds");
    return out;
}

static void test_views_and_unpack() {
    auto words = make_bf16_matrix(2048, 0x101u);
    auto v3 = encode_v3(words);
    auto v2 = encode_hmz3_v2_legacy(words);
    check(v3.size() < v2.size(), "v3 strictly smaller than v2 on 2048 BF16 weights");

    // Pad with 16-byte alignment to test aligned & misaligned dev pointers.
    alignas(16) std::vector<uint8_t> buf_v3 = v3;
    hm_zip3_v2 view3{};
    hm_zip3 view2{};
    check(zip3_v2_view(buf_v3.data(), buf_v3.data(), buf_v3.size(), words.size() * 2u, view3),
          "zip3_v2_view accepts valid v3 blob");
    check(zip3_view(v2.data(), v2.data(), v2.size(), words.size() * 2u, view2),
          "zip3_view accepts valid v2 blob");

    // Cross-version fail-closed rejection!
    hm_zip3_v2 bad3{};
    hm_zip3 bad2{};
    check(!zip3_v2_view(v2.data(), v2.data(), v2.size(), words.size() * 2u, bad3),
          "zip3_v2_view rejects v2 blob");
    check(!zip3_view(buf_v3.data(), buf_v3.data(), buf_v3.size(), words.size() * 2u, bad2),
          "zip3_view rejects v3 blob");

    // Misaligned device pointer rejected.
    check(!zip3_v2_view(buf_v3.data(), buf_v3.data() + 1, buf_v3.size(), words.size() * 2u, bad3),
          "zip3_v2_view rejects misaligned dev ptr");

    // storage_unpack roundtrip + cross-version rejection.
    std::vector<uint8_t> raw;
    check(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B_V2, v3.data(), v3.size(), words.size() * 2u,
                         raw) == 1,
          "storage_unpack decodes HM_HMIDX_STORAGE_ZIPSERV3B_V2");
    check(raw.size() == words.size() * 2u &&
              std::memcmp(raw.data(), words.data(), raw.size()) == 0,
          "storage_unpack HM_HMIDX_STORAGE_ZIPSERV3B_V2 bit-exact");
    check(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B_V2, v2.data(), v2.size(), words.size() * 2u,
                         raw) == 0,
          "storage_unpack V2 rejects v2 blob");
    check(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B, v3.data(), v3.size(), words.size() * 2u,
                         raw) == 0,
          "storage_unpack V1(v2) rejects v3 blob");
}

static void test_tensor_side_and_correction_weights() {
    // 2 rows x 10240 cols (= 2 * kHidden) for DFly correction_weights test!
    const uint32_t rows = 2, cols = 2 * kHidden;
    auto words = make_bf16_matrix(size_t(rows) * cols, 0x202u);
    auto v3 = encode_v3(words);
    auto v2 = encode_hmz3_v2_legacy(words);

    IndexTensor it{};
    it.name = "layers.0.attn.wq_a.weight";
    it.dtype = DType::BF16;
    it.section = HM_HMIDX_SECTION_TEXT;
    it.storage = HM_HMIDX_STORAGE_ZIPSERV3B_V2;
    it.local_rows = rows;
    it.local_cols = cols;
    it.glob_rows = rows;
    it.glob_cols = cols;
    it.logical_len = words.size() * 2u;
    it.stored_len = v3.size();

    check(tensor_side_bytes(it) == 0u, "native HMZ3-v2 consumes zero side-arena bytes");

    std::vector<uint8_t> side_buf(4096, 0u), raw;
    TensorSide side{side_buf.data(), side_buf.data(), side_buf.size()};
    TensorRef tr{};
    check(side.bind(it, v3.data(), v3.data(), raw, tr), "TensorSide::bind native HMZ3-v2");
    check(tr.is_zip3_v2 && !tr.is_zip3 && side.remaining == side_buf.size(),
          "TensorSide::bind sets is_zip3_v2 and leaves side arena untouched");

    // Cross-version v2 bytes under HM_HMIDX_STORAGE_ZIPSERV3B_V2 must fail closed!
    IndexTensor it_bad = it;
    it_bad.stored_len = v2.size();
    TensorRef tr_bad{};
    check(!side.bind(it_bad, v2.data(), v2.data(), raw, tr_bad),
          "TensorSide::bind fails closed on v2 blob marked ZIPSERV3B_V2");

    // Bind legacy v2 too so we can compare ops::correction_weights across raw/v2/v3.
    IndexTensor it_v2 = it;
    it_v2.storage = HM_HMIDX_STORAGE_ZIPSERV3B;
    it_v2.stored_len = v2.size();
    TensorRef tr_v2{};
    check(side.bind(it_v2, v2.data(), v2.data(), raw, tr_v2) && tr_v2.is_zip3 && !tr_v2.is_zip3_v2,
          "TensorSide::bind legacy HMZ3 v2 still works");

    bool cw_ok = true;
    for (unsigned r = 0; r < rows && cw_ok; ++r) {
        for (bool emb : {false, true}) {
            for (unsigned c = 0; c < unsigned(kHidden); c += 8u) {
                auto a = ops::correction_weights(words.data(), hm_zip3{}, hm_zip3_v2{}, r, c, emb);
                auto b = ops::correction_weights(nullptr, tr_v2.zip3, hm_zip3_v2{}, r, c, emb);
                auto d = ops::correction_weights(nullptr, hm_zip3{}, tr.zip3_v2, r, c, emb);
                auto legacy = ops::correction_weights(nullptr, tr_v2.zip3, r, c, emb);
                if (std::memcmp(&a, &b, sizeof(a)) != 0 ||
                    std::memcmp(&a, &d, sizeof(a)) != 0 ||
                    std::memcmp(&a, &legacy, sizeof(a)) != 0) {
                    cw_ok = false;
                    break;
                }
            }
        }
    }
    check(cw_ok, "ops::correction_weights 6-arg matches raw, v2, v3, and 5-arg legacy bit-for-bit");

    // Non-native DFly shared_experts tensor must unpack into side arena cleanly.
    IndexTensor it_dfly = it;
    it_dfly.section = HM_HMIDX_SECTION_DFLY;
    it_dfly.name = "layers.0.ffn.shared_experts.w1.weight";
    it_dfly.local_rows = 4;
    it_dfly.local_cols = 64;
    it_dfly.glob_rows = 4;
    it_dfly.glob_cols = 64;
    auto sw = make_bf16_matrix(256, 0x303u);
    auto sv3 = encode_v3(sw);
    it_dfly.logical_len = sw.size() * 2u;
    it_dfly.stored_len = sv3.size();
    check(tensor_side_bytes(it_dfly) == 512u, "DFly shared_experts v3 requests side-arena unpack");
    TensorRef tr_dfly{};
    check(side.bind(it_dfly, sv3.data(), sv3.data(), raw, tr_dfly),
          "TensorSide::bind unpacks DFly shared_experts v3 to side arena");
    check(!tr_dfly.is_zip3_v2 && !tr_dfly.is_zip3 &&
              std::memcmp(tr_dfly.ptr, sw.data(), sw.size() * 2u) == 0,
          "DFly shared_experts v3 unpacked bytes match raw BF16 bit-for-bit");
}

static void test_wo_a_group_subview_slicing() {
    // 2 groups x 16 rows x 32 cols = 1024 weights (group offset = 512, divisible by 256).
    const size_t group_elems = 512u;
    auto words = make_bf16_matrix(2u * group_elems, 0x404u);
    auto v3 = encode_v3(words);
    hm_zip3_v2 base{};
    check(zip3_v2_view(v3.data(), v3.data(), v3.size(), words.size() * 2u, base),
          "wo_a test base view");
    hm_zip3_v2 g1 = base;
    g1.sign_mantissa += group_elems;
    g1.planes += 3u * (group_elems / 32u);
    g1.super_prefix += group_elems / 256u;
    bool ok = true;
    for (size_t i = 0; i < group_elems; ++i) {
        if (hm::unzip(g1, i) != words[group_elems + i]) {
            ok = false;
            break;
        }
    }
    check(ok, "apply_wo_a 256-aligned group sub-view decodes exact group weights");
}

static void test_index_parsing_json_and_hmidx() {
    const std::string dir = "/tmp/hm_test_zip3v2_idx_" + std::to_string(getpid());
    std::filesystem::create_directories(dir);
    const std::string jpath = dir + "/rank0.manifest.json";
    {
        std::ofstream f(jpath);
        f << R"({"manifest_version":2,"rank":0,"world_size":3,)"
          << R"("sections":{"text":{"file":"rank0.text.bin","size":"16777216","sha256":"0000000000000000000000000000000000000000000000000000000000000000"}},)"
          << R"("tensors":[{"name":"layers.0.attn.wq_a.weight","dtype":"BF16","axis":"full","replicated":true,)"
          << R"("local_shape":[1280,5120],"logical_shape":[1280,5120],)"
          << R"("destination":{"section":"text","offset":"0","length":"13107200","stored_length":"9000000","logical_length":"13107200","storage":"zipserv3b_v2_bf16","stored_sha256":"1111111111111111111111111111111111111111111111111111111111111111"}}]})";
    }
    IndexFile idx{};
    auto st = parse_index_file(jpath.c_str(), 0, &idx);
    check(st == HM_ENGINE_OK && idx.tensors.size() == 1 &&
              idx.tensors[0].storage == HM_HMIDX_STORAGE_ZIPSERV3B_V2,
          "parse_index_file JSON parses zipserv3b_v2_bf16");

    // Unknown storage string rejected.
    const std::string bad_jpath = dir + "/rank0.bad.manifest.json";
    {
        std::ofstream f(bad_jpath);
        f << R"({"manifest_version":2,"rank":0,"world_size":3,)"
          << R"("sections":{"text":{"file":"rank0.text.bin","size":"16777216"}},)"
          << R"("tensors":[{"name":"layers.0.attn.wq_a.weight","dtype":"BF16","axis":"full","replicated":true,)"
          << R"("local_shape":[1280,5120],"logical_shape":[1280,5120],)"
          << R"("destination":{"section":"text","offset":"0","length":"13107200","stored_length":"9000000","logical_length":"13107200","storage":"zipserv3b_v99_bf16"}}]})";
    }
    IndexFile bad_idx{};
    check(parse_index_file(bad_jpath.c_str(), 0, &bad_idx) == HM_ENGINE_E_LOAD,
          "parse_index_file JSON rejects unknown storage mode");

    // Binary .hmidx with HM_HMIDX_STORAGE_ZIPSERV3B_V2 = 4 and unknown = 5.
    uint8_t msha[SHA256_DIGEST_LENGTH]{};
    {
        std::ifstream mf(jpath, std::ios::binary);
        std::string mdata((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        SHA256(reinterpret_cast<const uint8_t *>(mdata.data()), mdata.size(), msha);
    }
    auto write_hmidx = [&](const std::string &path, uint32_t storage_code) {
        const std::string sec_name = "rank0.text.bin";
        const std::string ten_name = "layers.0.attn.wq_a.weight";
        const std::string src_name = "model.safetensors";
        std::string strs;
        uint32_t sec_off = uint32_t(strs.size());
        strs += sec_name;
        strs.push_back('\0');
        uint32_t ten_off = uint32_t(strs.size());
        strs += ten_name;
        strs.push_back('\0');
        uint32_t src_off = uint32_t(strs.size());
        strs += src_name;
        strs.push_back('\0');

        hm_hmidx_header_t h{};
        std::memcpy(h.magic, HM_HMIDX_MAGIC, 4);
        h.version = HM_HMIDX_VERSION;
        h.engine_abi = HM_HMIDX_ENGINE_ABI_VERSION;
        h.rank = 0;
        h.world_size = 3;
        h.digest_alg = HM_HMIDX_DIGEST_SHA256;
        h.section_count = 1;
        h.tensor_count = 1;
        h.string_bytes = strs.size();
        h.section_offset = sizeof(hm_hmidx_header_t);
        h.string_offset = sizeof(hm_hmidx_header_t) + sizeof(hm_hmidx_section_t) +
                          sizeof(hm_hmidx_tensor_t);
        h.file_bytes = h.string_offset + h.string_bytes;
        std::memcpy(h.manifest_sha256, msha, 32);

        hm_hmidx_section_t s{};
        s.section = HM_HMIDX_SECTION_TEXT;
        s.name_offset = sec_off;
        s.name_len = uint32_t(sec_name.size());
        s.size = 16777216ull;

        hm_hmidx_tensor_t t{};
        t.source_length = 13107200ull;
        t.destination_offset = 0;
        t.logical_length = 13107200ull;
        t.stored_length = 9000000ull;
        t.layer = 0;
        t.expert = UINT32_MAX;
        t.section = HM_HMIDX_SECTION_TEXT;
        t.storage = storage_code;
        t.dtype = HM_HMIDX_DTYPE_BF16;
        t.axis = HM_HMIDX_AXIS_FULL;
        t.flags = HM_HMIDX_FLAG_REPLICATED;
        t.name_offset = ten_off;
        t.name_len = uint32_t(ten_name.size());
        t.source_file_offset = src_off;
        t.source_file_len = uint32_t(src_name.size());

        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&h), sizeof(h));
        f.write(reinterpret_cast<const char *>(&s), sizeof(s));
        f.write(reinterpret_cast<const char *>(&t), sizeof(t));
        f.write(strs.data(), std::streamsize(strs.size()));
    };

    const std::string hpath = dir + "/rank0.hmidx";
    write_hmidx(hpath, HM_HMIDX_STORAGE_ZIPSERV3B_V2);
    // Note: binary parse_index_file also verifies manifest slices when manifest exists,
    // or succeeds directly when no sidecar manifest? Check parse_index_file behavior!
    IndexFile hidx{};
    auto hst = parse_index_file(hpath.c_str(), 0, &hidx);
    // manifest_slices looks for matching rank0.manifest.json; we wrote one with matching tensor!
    check(hst == HM_ENGINE_OK && hidx.tensors.size() == 1 &&
              hidx.tensors[0].storage == HM_HMIDX_STORAGE_ZIPSERV3B_V2,
          "parse_index_file binary .hmidx parses HM_HMIDX_STORAGE_ZIPSERV3B_V2");

    const std::string bad_hpath = dir + "/rank0.bad.hmidx";
    write_hmidx(bad_hpath, 5u);
    IndexFile bad_hidx{};
    check(parse_index_file(bad_hpath.c_str(), 0, &bad_hidx) == HM_ENGINE_E_LOAD,
          "parse_index_file binary .hmidx rejects unknown storage code 5");

    std::filesystem::remove_all(dir);
}

static void test_inmem_v2_to_v3_conversion() {
    // 1. Env switch HALOMESH_ZIP3_V2_INMEM defaults false and fails closed on invalid values.
    const char *env_name = "HALOMESH_ZIP3_V2_INMEM";
    const char *old = std::getenv(env_name);
    const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
    bool enabled = true;
    check(unsetenv(env_name) == 0 && parse_zip3_v2_inmem_env(enabled) && !enabled,
          "HALOMESH_ZIP3_V2_INMEM unset defaults false");
    check(setenv(env_name, "0", 1) == 0 && parse_zip3_v2_inmem_env(enabled) && !enabled,
          "HALOMESH_ZIP3_V2_INMEM=0 disables in-memory conversion");
    check(setenv(env_name, "1", 1) == 0 && parse_zip3_v2_inmem_env(enabled) && enabled,
          "HALOMESH_ZIP3_V2_INMEM=1 enables opt-in in-memory conversion");
    for (const char *bad : {"", "2", "-1", "true", "yes", "1 "}) {
        check(setenv(env_name, bad, 1) == 0 && !parse_zip3_v2_inmem_env(enabled),
              std::string("HALOMESH_ZIP3_V2_INMEM rejects invalid value: ") + bad);
    }
    check(unsetenv(env_name) == 0, "unsetenv restore");
    if (saved) check(setenv(env_name, saved->c_str(), 1) == 0, "restore HALOMESH_ZIP3_V2_INMEM");

    // 2. Strict lossless in-memory v2 -> v3 conversion across multiple block counts
    //    (32 = 1 block, 256 = 1 superblock, 2048 = 8 superblocks, 2304 = non-power-of-2).
    for (size_t n : {size_t(32), size_t(256), size_t(2048), size_t(2304)}) {
        auto words = make_bf16_matrix(n, 0x505u + n);
        auto v2 = encode_hmz3_v2_legacy(words);
        auto v3_ref = encode_v3(words);
        const size_t old_len = v2.size();
        alignas(16) std::vector<uint8_t> ram_buf = v2;
        hm_zip3_v2 view{};
        size_t new_len = 0;
        check(zip3_convert_v2_to_v3_inmem(ram_buf.data(), ram_buf.data(), old_len, n * 2u, view,
                                          &new_len),
              "zip3_convert_v2_to_v3_inmem succeeds for n=" + std::to_string(n));
        check(new_len == v3_ref.size() && new_len <= old_len,
              "in-memory v3 exact length matches encoder for n=" + std::to_string(n));
        bool tail_zero = true;
        for (size_t i = new_len; i < old_len; ++i)
            if (ram_buf[i] != 0u) tail_zero = false;
        check(tail_zero, "in-memory v3 zeroes freed tail bytes for n=" + std::to_string(n));

        std::vector<uint8_t> decoded;
        check(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B_V2, ram_buf.data(), new_len, n * 2u,
                             decoded) == 1 &&
                  decoded.size() == n * 2u &&
                  std::memcmp(decoded.data(), words.data(), n * 2u) == 0,
              "in-memory v3 unpacks 0-bit identical to raw BF16 for n=" + std::to_string(n));

        bool elem_ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (hm::unzip(view, i) != words[i]) {
                elem_ok = false;
                break;
            }
        }
        check(elem_ok, "in-memory v3 device view decodes every element bit-exact for n=" +
                           std::to_string(n));
    }

    // 3. Fail-closed checks: corrupt prefix, wrong version (already v3), nonzero sentinel,
    //    misaligned device pointer.
    auto words = make_bf16_matrix(512, 0x606u);
    auto v2_ok = encode_hmz3_v2_legacy(words);
    auto v3_ok = encode_v3(words);
    hm_zip3_v2 bad_view{};
    {
        auto buf = v3_ok;
        check(!zip3_convert_v2_to_v3_inmem(buf.data(), buf.data(), buf.size(), words.size() * 2u,
                                           bad_view),
              "in-memory v2->v3 rejects v3 input");
    }
    {
        auto buf = v2_ok;
        buf.back() = 1u; // corrupt sentinel
        check(!zip3_convert_v2_to_v3_inmem(buf.data(), buf.data(), buf.size(), words.size() * 2u,
                                           bad_view),
              "in-memory v2->v3 rejects nonzero sentinel");
    }
    {
        auto buf = v2_ok;
        // Corrupt block 1 prefix entry (40 + n + 12*blocks + 4).
        const size_t pref1 = 40u + words.size() + (words.size() / 32u) * 12u + 4u;
        buf[pref1] ^= 1u;
        check(!zip3_convert_v2_to_v3_inmem(buf.data(), buf.data(), buf.size(), words.size() * 2u,
                                           bad_view),
              "in-memory v2->v3 rejects corrupted per-block prefix");
    }
    {
        auto buf = v2_ok;
        check(!zip3_convert_v2_to_v3_inmem(buf.data(), buf.data() + 1, buf.size(),
                                           words.size() * 2u, bad_view),
              "in-memory v2->v3 rejects misaligned device pointer");
    }
}

int main() {
    test_views_and_unpack();
    test_tensor_side_and_correction_weights();
    test_wo_a_group_subview_slicing();
    test_index_parsing_json_and_hmidx();
    test_inmem_v2_to_v3_conversion();
    std::printf("HMZ3-V2 LOADER SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures == 0 ? 0 : 1;
}
